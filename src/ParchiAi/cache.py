"""OWNER: B — scoped semantic cache with Redis or SQLite/cosine storage."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ParchiAi.types import CacheHit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = ROOT / "out" / "cache.sqlite"
SCOPE_FIELDS = (
    "policy_version", "profile", "grade", "city_tier", "intent_bucket",
)
REDIS_PREFIX = "parchia:semantic-cache:"

_backend_override: str | None = None
_db_path: Path = Path(os.getenv("PARCHIAI_CACHE_DB", DEFAULT_DB_PATH))
_redis_client: Any | None = None
_default_threshold = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95"))


def configure_cache(
    backend: str | None = None,
    *,
    db_path: str | Path | None = None,
    redis_client: Any | None = None,
    threshold: float | None = None,
) -> None:
    """Set backend/configuration; intended for startup wiring and isolated tests."""
    global _backend_override, _db_path, _redis_client, _default_threshold
    if backend not in {None, "auto", "sqlite", "redis"}:
        raise ValueError("cache backend must be auto, sqlite, or redis")
    _backend_override = None if backend in {None, "auto"} else backend
    if db_path is not None:
        _db_path = Path(db_path)
    if redis_client is not None:
        _redis_client = redis_client
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise ValueError("similarity threshold must be between 0 and 1")
        _default_threshold = float(threshold)


def reset_cache() -> None:
    """Reset in-process settings; does not delete persistent cache contents."""
    global _backend_override, _db_path, _redis_client, _default_threshold
    _backend_override = None
    _db_path = Path(os.getenv("PARCHIAI_CACHE_DB", DEFAULT_DB_PATH))
    _redis_client = None
    _default_threshold = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95"))


def backend_name() -> str:
    backend = _backend_override or os.getenv("PARCHIAI_CACHE_BACKEND", "auto").lower()
    if backend == "sqlite":
        return "sqlite"
    if backend == "redis":
        return "redis" if _redis() is not None else "sqlite"
    return "redis" if _redis() is not None else "sqlite"


def _redis():
    global _redis_client
    if _redis_client is not None:
        try:
            _redis_client.ping()
            return _redis_client
        except Exception:
            return None
    url = os.getenv("REDIS_URL", "").strip()
    if not url:
        return None
    try:
        import redis

        client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=0.25)
        client.ping()
        _redis_client = client
        return client
    except Exception:
        return None


def _scope_values(scope: Any) -> tuple[Any, ...]:
    if isinstance(scope, dict):
        values = tuple(scope.get(field) for field in SCOPE_FIELDS)
    elif isinstance(scope, (tuple, list)):
        values = tuple(scope[: len(SCOPE_FIELDS)])
    else:
        raise TypeError("cache scope must be a mapping or a five-element tuple")
    if len(values) != len(SCOPE_FIELDS) or any(value is None for value in values):
        raise ValueError(f"cache scope must include {', '.join(SCOPE_FIELDS)}")
    return values


def _scope_json(scope: Any) -> str:
    return json.dumps(_scope_values(scope), ensure_ascii=False, separators=(",", ":"))


def _scope_hash(scope_json: str) -> str:
    return hashlib.sha256(scope_json.encode("utf-8")).hexdigest()


def _vector_json(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    if not isinstance(vector, (list, tuple)) or not vector:
        raise ValueError("query_vec must be a non-empty vector")
    result = [float(value) for value in vector]
    if any(not math.isfinite(value) for value in result):
        raise ValueError("query_vec values must be finite")
    return result


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _ensure_sqlite() -> None:
    _db_path.parent.mkdir(parents=True, exist_ok=True)
    with _sqlite_db() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS semantic_cache (
                cache_id TEXT PRIMARY KEY,
                scope_json TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                answer_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_semantic_cache_scope "
            "ON semantic_cache(scope_json)"
        )


@contextmanager
def _sqlite_db():
    connection = sqlite3.connect(_db_path, timeout=30)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _entries(scope_json: str, backend: str) -> list[tuple[str, list[float], dict[str, Any]]]:
    entries: list[tuple[str, list[float], dict[str, Any]]] = []
    if backend == "redis":
        client = _redis()
        if client is not None:
            prefix = REDIS_PREFIX + _scope_hash(scope_json) + ":*"
            try:
                for key in client.scan_iter(match=prefix):
                    raw = client.get(key)
                    if raw is None:
                        continue
                    value = json.loads(raw)
                    if value.get("scope_json") == scope_json:
                        entries.append(
                            (str(key), value["vector"], value["answer"])
                        )
                return entries
            except Exception:
                # A server may become unavailable after startup. Keep correctness
                # by falling back to the local SQLite store for this operation.
                return _entries(scope_json, "sqlite")
    _ensure_sqlite()
    with _sqlite_db() as connection:
        rows = connection.execute(
            "SELECT cache_id, vector_json, answer_json FROM semantic_cache "
            "WHERE scope_json = ?",
            (scope_json,),
        ).fetchall()
    for cache_id, vector_json, answer_json in rows:
        try:
            entries.append(
                (cache_id, json.loads(vector_json), json.loads(answer_json))
            )
        except (json.JSONDecodeError, TypeError):
            continue
    return entries


def _record_lookup(ledger, *, hit: bool, similarity: float, threshold: float,
                   latency_ms: float, backend: str) -> None:
    if ledger is None or not hasattr(ledger, "record"):
        return
    ledger.record(
        "cache_lookup",
        units=0,
        unit_name="n/a",
        latency_ms=latency_ms,
        cache_hit=hit,
        token_source="n/a",
        meta={
            "cache_hit": hit,
            "best_similarity": round(float(similarity), 6),
            "threshold": float(threshold),
            "latency_ms": float(latency_ms),
            "backend": backend,
        },
    )


def lookup(scope, query_vec, ledger) -> CacheHit | None:
    """Return a same-scope answer above threshold and account for every lookup."""
    started = time.perf_counter()
    threshold = float(scope.get("cache_similarity", _default_threshold)) \
        if isinstance(scope, dict) else _default_threshold
    if not 0 <= threshold <= 1:
        threshold = _default_threshold
    scope_json = _scope_json(scope)
    vector = _vector_json(query_vec)
    backend = backend_name()
    best_similarity = -1.0
    best_answer: dict[str, Any] | None = None
    if not (isinstance(scope, dict) and scope.get("cacheable") is False):
        for _, candidate, answer in _entries(scope_json, backend):
            # Entries written before this marker, or from any unverified path,
            # are never surfaced as answers.
            if not isinstance(answer, dict) or answer.get("verified") is not True:
                continue
            if isinstance(scope, dict) and scope.get("trust_evidence_required"):
                meta = answer.get("meta")
                trust = meta.get("trust_evidence") if isinstance(meta, dict) else None
                evidence = trust.get("evidence") if isinstance(trust, dict) else None
                if (
                    not isinstance(trust, dict)
                    or trust.get("verification_status") != "passed"
                    or not isinstance(evidence, list)
                    or not evidence
                    or any(
                        not isinstance(item, dict) or not item.get("supporting_sentence")
                        for item in evidence
                    )
                ):
                    continue
            # Pre-dependency cache rows cannot be invalidated safely. Keep them
            # on disk for auditability, but never use them as answers.
            if not answer.get("source_chunk_ids"):
                continue
            similarity = _cosine(vector, candidate)
            if similarity > best_similarity:
                best_similarity, best_answer = similarity, answer
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hit = best_answer is not None and best_similarity >= threshold
    _record_lookup(
        ledger, hit=hit, similarity=max(0.0, best_similarity), threshold=threshold,
        latency_ms=elapsed_ms, backend=backend,
    )
    if not hit:
        return None
    return CacheHit(
        answer=str(best_answer.get("answer", "")),
        similarity=float(best_similarity),
        citations=list(best_answer.get("citations") or []),
        meta=dict(best_answer.get("meta") or {}),
    )


def store(
    scope,
    query_vec,
    answer,
    ledger,
    *,
    verified: bool = False,
    source_chunk_ids: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Store only a positively verified, non-refusal answer."""
    if not verified:
        return
    if isinstance(scope, dict) and scope.get("cacheable") is False:
        return
    if isinstance(answer, CacheHit):
        answer_value = {
            "answer": answer.answer,
            "citations": answer.citations,
            "meta": answer.meta,
        }
    elif isinstance(answer, dict):
        answer_value = answer
    else:
        answer_value = {"answer": str(answer), "citations": [], "meta": {}}
    dependencies = source_chunk_ids
    if dependencies is None:
        dependencies = answer_value.get("source_chunk_ids")
    dependencies = sorted({
        str(chunk_id) for chunk_id in (dependencies or ()) if chunk_id
    })
    # An answer without provenance cannot be selectively invalidated. Do not
    # persist it, even if its caller marks it verified.
    if not dependencies:
        return
    scope_json = _scope_json(scope)
    vector = _vector_json(query_vec)
    payload = {
        "answer": str(answer_value.get("answer", "")),
        "citations": list(answer_value.get("citations") or []),
        "meta": dict(answer_value.get("meta") or {}),
        "source_chunk_ids": dependencies,
        "verified": True,
    }
    backend = backend_name()
    if backend == "redis":
        client = _redis()
        if client is not None:
            key = REDIS_PREFIX + _scope_hash(scope_json) + ":" + uuid.uuid4().hex
            value = json.dumps(
                {"scope_json": scope_json, "vector": vector, "answer": payload},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            try:
                client.set(key, value)
                return
            except Exception:
                pass
    _ensure_sqlite()
    with _sqlite_db() as connection:
        connection.execute(
            "INSERT INTO semantic_cache(cache_id, scope_json, vector_json, answer_json) "
            "VALUES (?, ?, ?, ?)",
            (
                uuid.uuid4().hex,
                scope_json,
                json.dumps(vector, separators=(",", ":")),
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            ),
        )


def invalidate_chunks(chunk_ids: list[str] | tuple[str, ...] | set[str]) -> int:
    """Delete only cache entries whose stored provenance intersects chunk_ids."""
    changed = {str(chunk_id) for chunk_id in chunk_ids if chunk_id}
    if not changed:
        return 0

    removed = 0
    client = _redis()
    configured_backend = _backend_override or os.getenv(
        "PARCHIAI_CACHE_BACKEND", "auto"
    ).lower()
    redis_expected = (
        configured_backend == "redis"
        or (
            configured_backend == "auto"
            and bool(os.getenv("REDIS_URL", "").strip())
        )
    )
    if redis_expected and client is None:
        raise RuntimeError(
            "Cannot safely invalidate Redis cache entries while Redis is unavailable"
        )
    if client is not None:
        try:
            for key in list(client.scan_iter(match=REDIS_PREFIX + "*")):
                raw = client.get(key)
                if raw is None:
                    continue
                try:
                    entry = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                dependencies = {
                    str(value) for value in (entry.get("answer") or {}).get(
                        "source_chunk_ids", []
                    )
                }
                if changed.intersection(dependencies):
                    client.delete(key)
                    removed += 1
        except Exception as exc:
            raise RuntimeError(
                "Cannot safely invalidate Redis cache entries"
            ) from exc

    _ensure_sqlite()
    with _sqlite_db() as connection:
        rows = connection.execute(
            "SELECT cache_id, answer_json FROM semantic_cache"
        ).fetchall()
        delete_ids = []
        for cache_id, answer_json in rows:
            try:
                entry = json.loads(answer_json)
            except (json.JSONDecodeError, TypeError):
                continue
            dependencies = {
                str(value) for value in entry.get("source_chunk_ids", [])
            }
            if changed.intersection(dependencies):
                delete_ids.append(cache_id)
        if delete_ids:
            connection.executemany(
                "DELETE FROM semantic_cache WHERE cache_id=?",
                [(cache_id,) for cache_id in delete_ids],
            )
            removed += len(delete_ids)
    return removed


def is_cacheable_query(
    query: str,
    *,
    turn_count: int = 0,
    clarification: bool = False,
    refused: bool = False,
    escalated: bool = False,
    entities: dict[str, Any] | None = None,
) -> bool:
    """Conservative eligibility filter for self-contained factual lookups."""
    if clarification or refused or escalated:
        return False
    lowered = " ".join(query.casefold().split())
    if not lowered or not ("?" in query or lowered.startswith(("what ", "how ", "which ", "is ", "are ", "can ", "do "))):
        return False
    blocked = (
        "and ", "what about", "how about", "instead", "also", "extra night",
        "exception", "weekend", "unless", "if i", "my previous", "that trip",
        "those ", "same ", "pet ", "traffic fine",
    )
    if any(term in lowered for term in blocked):
        return False
    if re.search(r"\b(he|she|they|it|that|those|there|same)\b", lowered):
        return False
    if entities and entities.get("amount_inr") is not None and any(
        word in lowered for word in ("claim", "can i", "should i")
    ):
        return False
    return True
