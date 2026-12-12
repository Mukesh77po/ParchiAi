from __future__ import annotations

import fnmatch
import json

import pytest

from ParchiAi import cache


class CaptureLedger:
    def __init__(self):
        self.rows = []

    def record(self, stage, **kwargs):
        self.rows.append((stage, kwargs))


class FakeRedis:
    """Small Redis protocol fixture so the real Redis cache path is exercised."""

    def __init__(self):
        self.values = {}

    def ping(self):
        return True

    def set(self, key, value):
        self.values[key] = value

    def get(self, key):
        return self.values.get(key)

    def delete(self, key):
        self.values.pop(key, None)

    def scan_iter(self, match):
        return (key for key in self.values if fnmatch.fnmatch(key, match))

    def flushdb(self):
        self.values.clear()


def _scope(**overrides):
    values = {
        "policy_version": "v1.0",
        "profile": "optimized",
        "grade": "L3",
        "city_tier": "Tier-1",
        "intent_bucket": "accommodation",
        "cache_similarity": 0.95,
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize("backend", ["sqlite", "redis"])
def test_sqlite_and_redis_share_miss_store_hit_contract(tmp_path, backend):
    cache.reset_cache()
    client = FakeRedis() if backend == "redis" else None
    cache.configure_cache(
        backend,
        db_path=tmp_path / "cache.sqlite",
        redis_client=client,
    )
    ledger = CaptureLedger()
    vector = [1.0, 0.0, 0.0]

    assert cache.lookup(_scope(), vector, ledger) is None
    cache.store(
        _scope(),
        vector,
        {"answer": "₹7,000 [03_accommodation.md §3.2]",
          "citations": ["03_accommodation.md §3.2"]},
        ledger,
        verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    hit = cache.lookup(_scope(), vector, ledger)

    assert hit is not None
    assert hit.answer == "₹7,000 [03_accommodation.md §3.2]"
    assert hit.citations == ["03_accommodation.md §3.2"]
    assert [row[1]["meta"]["cache_hit"] for row in ledger.rows] == [False, True]
    assert all("best_similarity" in row[1]["meta"] for row in ledger.rows)
    assert all("threshold" in row[1]["meta"] for row in ledger.rows)
    assert all("latency_ms" in row[1]["meta"] for row in ledger.rows)
    assert cache.backend_name() == backend
    cache.reset_cache()


def test_scope_and_policy_version_isolation(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    vector = [0.0, 1.0]
    cache.store(
        _scope(), vector, "L3 answer", ledger, verified=True,
        source_chunk_ids=["hotel-chunk"],
    )

    assert cache.lookup(_scope(grade="L1"), vector, ledger) is None
    assert cache.lookup(_scope(grade="L4"), vector, ledger) is None
    assert cache.lookup(_scope(policy_version="v2.0"), vector, ledger) is None
    assert cache.lookup(_scope(), vector, ledger).answer == "L3 answer"
    cache.reset_cache()


def test_threshold_can_be_overridden_per_lookup(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    cache.store(
        _scope(), [1.0, 0.0], "answer", ledger, verified=True,
        source_chunk_ids=["hotel-chunk"],
    )

    assert cache.lookup(_scope(cache_similarity=0.99), [0.95, 0.31], ledger) is None
    hit = cache.lookup(_scope(cache_similarity=0.90), [0.95, 0.31], ledger)
    assert hit is not None
    assert hit.answer == "answer"
    cache.reset_cache()


def test_lookup_logs_disabled_cache_as_miss_without_storing(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    scope = _scope(cacheable=False)
    assert cache.lookup(scope, [1.0, 0.0], ledger) is None
    cache.store(
        scope, [1.0, 0.0], "should not store", ledger, verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    assert cache.lookup(_scope(), [1.0, 0.0], ledger) is None
    cache.reset_cache()


def test_unreachable_redis_falls_back_silently_to_sqlite(tmp_path):
    class DownRedis(FakeRedis):
        def ping(self):
            raise ConnectionError("down")

    cache.reset_cache()
    cache.configure_cache(
        "redis", db_path=tmp_path / "cache.sqlite", redis_client=DownRedis()
    )
    assert cache.backend_name() == "sqlite"
    cache.store(
        _scope(), [1.0], "local", None, verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    assert cache.lookup(_scope(), [1.0], None).answer == "local"
    cache.reset_cache()


def test_unverified_answers_are_never_cached_or_served(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    cache.store(_scope(), [1.0, 0.0], "unverified answer", ledger)
    assert cache.lookup(_scope(), [1.0, 0.0], ledger) is None
    cache.store(
        _scope(), [1.0, 0.0], "verified answer", ledger, verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    assert cache.lookup(_scope(), [1.0, 0.0], ledger).answer == "verified answer"
    cache.reset_cache()


@pytest.mark.parametrize("backend", ["sqlite", "redis"])
def test_chunk_invalidation_removes_only_dependent_entries(tmp_path, backend):
    cache.reset_cache()
    cache.configure_cache(
        backend,
        db_path=tmp_path / "cache.sqlite",
        redis_client=FakeRedis() if backend == "redis" else None,
    )
    ledger = CaptureLedger()
    vector = [1.0, 0.0]
    dependent_scope = _scope()
    unrelated_scope = _scope(intent_bucket="meal")

    cache.store(
        dependent_scope, vector, "old hotel rule", ledger, verified=True,
        source_chunk_ids=["changed-hotel-chunk"],
    )
    cache.store(
        unrelated_scope, vector, "unrelated meal rule", ledger, verified=True,
        source_chunk_ids=["unchanged-meal-chunk"],
    )

    assert cache.invalidate_chunks({"changed-hotel-chunk"}) == 1
    assert cache.lookup(dependent_scope, vector, ledger) is None
    unrelated = cache.lookup(unrelated_scope, vector, ledger)
    assert unrelated is not None
    assert unrelated.answer == "unrelated meal rule"
    cache.reset_cache()


def test_legacy_cache_entries_without_chunk_provenance_are_never_served(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    scope = _scope()
    vector = [1.0, 0.0]

    cache.store(scope, vector, "untracked answer", ledger, verified=True)

    assert cache.lookup(scope, vector, ledger) is None
    cache.reset_cache()


def test_trust_mode_lookup_ignores_verified_legacy_entries_without_proof(tmp_path):
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    ledger = CaptureLedger()
    vector = [1.0, 0.0]
    scope = _scope(trust_evidence_required=True)
    cache.store(
        _scope(),
        vector,
        {"answer": "A verified legacy answer", "citations": ["03_accommodation.md §3.2"]},
        ledger,
        verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    assert cache.lookup(scope, vector, ledger) is None
    cache.store(
        _scope(),
        vector,
        {
            "answer": "A proof-bearing answer",
            "citations": ["03_accommodation.md §3.2"],
            "meta": {
                "trust_evidence": {
                    "verification_status": "passed",
                    "evidence": [{"supporting_sentence": "Exact source sentence."}],
                }
            },
        },
        ledger,
        verified=True,
        source_chunk_ids=["hotel-chunk"],
    )
    assert cache.lookup(scope, vector, ledger).answer == "A proof-bearing answer"
    cache.reset_cache()


def test_index_update_fails_closed_if_configured_redis_cannot_be_invalidated(tmp_path):
    class DownRedis(FakeRedis):
        def ping(self):
            raise ConnectionError("down")

    cache.reset_cache()
    cache.configure_cache(
        "redis",
        db_path=tmp_path / "cache.sqlite",
        redis_client=DownRedis(),
    )
    with pytest.raises(RuntimeError, match="safely invalidate Redis"):
        cache.invalidate_chunks({"changed-chunk"})
    cache.reset_cache()


@pytest.mark.parametrize(
    "query,kwargs,expected",
    [
        ("What is the hotel cap for L3 in Mumbai?", {}, True),
        ("And meals?", {}, False),
        ("Can I stay an extra night for the weekend?", {}, False),
        ("Can I claim pet travel?", {}, False),
        ("What is the cap?", {"clarification": True}, False),
        ("What is the cap?", {"refused": True}, False),
    ],
)
def test_cacheability_rules(query, kwargs, expected):
    assert cache.is_cacheable_query(query, **kwargs) is expected
