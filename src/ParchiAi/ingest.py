"""OWNER: A — heading-aware policy ingestion into persistent Chroma."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from difflib import unified_diff
from pathlib import Path
from typing import Any, Iterable

import chromadb

from ParchiAi.config import ROOT, load_pricing
from ParchiAi.llm import _estimate_tokens, embed
from ParchiAi.types import fmt_money


@dataclass
class PolicyChunk:
    text: str
    metadata: dict[str, Any]
    id: str


def _token_count(text: str) -> int:
    return _estimate_tokens([{"content": text}])


def _section_number(heading: str, fallback: str) -> str:
    match = re.match(r"^\s*(\d+(?:\.\d+)*)\b", heading)
    if match:
        return match.group(1)
    return fallback


def _extract_effective_date(text: str) -> str:
    match = re.search(r"(?im)^(?:effective[_ ]date|effective):\s*(.+?)\s*$", text[:1200])
    return match.group(1).strip() if match else "unspecified"


def _heading_depth(markdown_heading: str) -> int:
    marks = re.match(r"^\s*(#+)\s+", markdown_heading)
    if marks:
        return len(marks.group(1))
    number = re.match(r"^\s*(\d+(?:\.\d+)*)\b", markdown_heading)
    if number:
        return number.group(1).count(".") + 1
    return 1


def _parse_sections(text: str, filename: str) -> list[tuple[str, str, str, int, int]]:
    """Return heading, section number, body, and body character offsets."""
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line)

    headings: list[tuple[int, str, int]] = []
    for line_no, line in enumerate(lines):
        if re.match(r"^\s{0,3}#{1,6}\s+", line):
            heading = re.sub(r"^\s{0,3}#{1,6}\s+", "", line).strip()
            headings.append((line_no, heading, _heading_depth(line)))
        elif re.match(r"^\s*\d+(?:\.\d+)*\s+\S", line):
            # Support numbered headings written without Markdown markers.
            headings.append((line_no, line.strip(), _heading_depth(line)))

    if not headings:
        return [("", "0", text, 0, len(text))]

    results: list[tuple[str, str, str, int, int]] = []
    path: list[str] = []
    for index, (line_no, heading, depth) in enumerate(headings):
        path = path[: max(depth - 1, 0)]
        path.append(heading)
        body_start_line = line_no + 1
        body_end_line = headings[index + 1][0] if index + 1 < len(headings) else len(lines)
        body_start = offsets[body_start_line] if body_start_line < len(offsets) else len(text)
        body_end = offsets[body_end_line] if body_end_line < len(offsets) else len(text)
        body = "".join(lines[body_start_line:body_end_line]).strip()
        searchable_body = re.sub(
            r"(?im)^(?:effective[_ ]date|effective):\s*.+?$", "", body
        ).strip()
        # Carry the full hierarchy in a stable prefix for the chunker.
        full_heading = " > ".join(path)
        number = _section_number(heading, str(index + 1))
        if searchable_body:
            results.append((full_heading, number, body, body_start, body_end))
    return results


def _line_units(section_text: str) -> list[str]:
    """Group consecutive Markdown table rows as one unit so no row is split."""
    lines = section_text.splitlines()
    units: list[str] = []
    table_rows: list[str] = []
    for line in lines:
        if line.lstrip().startswith("|"):
            table_rows.append(line)
            continue
        if table_rows:
            units.append("\n".join(table_rows))
            table_rows = []
        if line.strip():
            units.append(line)
    if table_rows:
        units.append("\n".join(table_rows))
    return units


def _chunk_units(
    units: list[str], *, max_tokens: int = 350, overlap_tokens: int = 60
) -> list[tuple[str, int, int]]:
    """Chunk section units while retaining a token-sized overlap."""
    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < len(units):
        end = start
        current: list[str] = []
        count = 0
        while end < len(units):
            unit_tokens = _token_count(units[end])
            if current and count + unit_tokens > max_tokens:
                break
            current.append(units[end])
            count += unit_tokens
            end += 1
            # An oversized table unit is kept whole, never split mid-row.
            if count >= max_tokens:
                break
        if not current:
            current = [units[start]]
            end = start + 1
        chunks.append(("\n".join(current), start, end))
        if end >= len(units):
            break
        next_start = end
        overlap = 0
        while next_start > start + 1:
            prior_tokens = _token_count(units[next_start - 1])
            if overlap + prior_tokens > overlap_tokens:
                break
            overlap += prior_tokens
            next_start -= 1
        start = max(start + 1, next_start)
    return chunks


def split_policy_file(
    path: str | Path,
    *,
    policy_version: str = "v1.0",
    max_tokens: int = 350,
    overlap_tokens: int = 60,
) -> list[PolicyChunk]:
    path = Path(path)
    original = path.read_text(encoding="utf-8")
    sections = _parse_sections(original, path.name)
    effective_date = _extract_effective_date(original)
    output: list[PolicyChunk] = []
    for heading_path, section_number, body, body_start, _ in sections:
        units = _line_units(body)
        unit_offsets: list[int] = []
        cursor = 0
        for unit in units:
            unit_offsets.append(cursor)
            cursor += len(unit) + 1
        for chunk_text, start_unit, end_unit in _chunk_units(
            units, max_tokens=max_tokens, overlap_tokens=overlap_tokens
        ):
            content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            char_start = body_start + (unit_offsets[start_unit] if start_unit < len(unit_offsets) else 0)
            end_unit_index = max(start_unit, end_unit - 1)
            char_end = body_start + (
                unit_offsets[end_unit_index] + len(units[end_unit_index])
                if end_unit_index < len(units) else len(body)
            )
            metadata = {
                "policy_version": policy_version,
                "doc_id": path.stem,
                "file": path.name,
                "section_number": section_number,
                "heading_path": heading_path or path.stem,
                "effective_date": effective_date,
                "char_start": int(char_start),
                "char_end": int(char_end),
                "content_hash": content_hash,
            }
            identity = "\0".join(
                [policy_version, path.name, str(char_start), str(char_end), chunk_text]
            ).encode("utf-8")
            chunk_id = hashlib.sha256(identity).hexdigest()
            output.append(PolicyChunk(text=chunk_text, metadata=metadata, id=chunk_id))
    return output


def _collection_name(policy_version: str) -> str:
    safe_version = re.sub(r"[^A-Za-z0-9_-]", "_", policy_version)
    return f"policies_{safe_version}"


def ingest(
    policies_dir: str | Path,
    *,
    persist_dir: str | Path = ROOT / "out" / "chroma",
    policy_version: str = "v1.0",
    batch_size: int = 64,
    max_tokens: int = 350,
    overlap_tokens: int = 60,
    pricing_path: str | Path | None = None,
    policy_facts_db_path: str | Path | None = None,
    cost_output_path: str | Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    policies_dir = Path(policies_dir)
    files = sorted(policies_dir.rglob("*.md"))
    if not files:
        raise FileNotFoundError(f"No Markdown policy documents found in {policies_dir}")
    chunks = [
        chunk
        for path in files
        for chunk in split_policy_file(
            path, policy_version=policy_version,
            max_tokens=max_tokens, overlap_tokens=overlap_tokens,
        )
    ]
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    collection_name = _collection_name(policy_version)
    # Recreate only this version's collection so embedding dimensions can
    # safely change between backends and stale documents are removed.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        collection_name, metadata={"hnsw:space": "cosine"}
    )

    embedding_tokens = sum(_token_count(chunk.text) for chunk in chunks)
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        vectors = embed([item.text for item in batch])
        collection.upsert(
            ids=[item.id for item in batch],
            documents=[item.text for item in batch],
            metadatas=[item.metadata for item in batch],
            embeddings=vectors,
        )
    from ParchiAi.policy_tables import build_policy_facts

    policy_facts_path = Path(
        policy_facts_db_path
        or os.getenv("PARCHIAI_POLICY_FACTS_DB")
        or ROOT / "out" / "policy_facts.sqlite"
    )
    policy_fact_count = build_policy_facts(
        chunks,
        policy_version=policy_version,
        db_path=policy_facts_path,
    )
    wall_seconds = time.perf_counter() - started
    pricing = load_pricing(pricing_path or ROOT / "config" / "pricing.yaml", enforce=False)
    hourly = pricing.get("infra", {}).get("host_hourly_usd")
    host_cost: float | str = wall_seconds / 3600 * float(hourly) if isinstance(hourly, (int, float)) else "TBD"
    embedding_price = pricing.get("embeddings", {}).get("input_per_1m_tokens_usd")
    embedding_cost: float | str = (
        embedding_tokens / 1_000_000 * float(embedding_price)
        if isinstance(embedding_price, (int, float)) else "TBD"
    )
    result = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "policy_version": policy_version,
        "collection": _collection_name(policy_version),
        "chunk_count": collection.count(),
        "policy_fact_count": policy_fact_count,
        "policy_facts_db": str(policy_facts_path),
        "embedding_tokens": embedding_tokens,
        "embedding_token_source": "estimated",
        "embedding_cost_usd": embedding_cost,
        "wall_seconds": wall_seconds,
        "host_seconds": wall_seconds,
        "host_hourly_usd": hourly if isinstance(hourly, (int, float)) else "TBD",
        "host_cost_usd": host_cost,
        "embedding_backend": "sentence-transformers"
        if _sentence_transformers_available() and os.getenv("PARCHIAI_EMBEDDING_BACKEND") != "hash"
        else "deterministic-hash-fallback",
    }
    output = Path(cost_output_path) if cost_output_path else ROOT / "out" / "ingestion_cost.json"
    result["ingestion_cost_path"] = str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    client.close()
    return result


def _chunk_key(file_name: str, section: str, content_hash: str) -> tuple[str, str, str]:
    return file_name, str(section), content_hash


def _content_hash(text: str, metadata: dict[str, Any]) -> str:
    # Verify the stored marker against the actual document so an old/corrupt
    # metadata value can never make changed source text appear unchanged.
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stored = metadata.get("content_hash")
    if isinstance(stored, str) and stored == actual:
        return stored
    return actual


def _existing_records(collection) -> list[dict[str, Any]]:
    result = collection.get(include=["documents", "metadatas", "embeddings"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    embeddings = result.get("embeddings")
    records = []
    for index, chunk_id in enumerate(ids):
        metadata = dict(metadatas[index] or {})
        text = str(documents[index] or "")
        embedding = embeddings[index] if embeddings is not None else None
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        records.append({
            "id": str(chunk_id),
            "text": text,
            "metadata": metadata,
            "content_hash": _content_hash(text, metadata),
            "embedding": embedding,
        })
    return records


def _record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    metadata = record["metadata"]
    return _chunk_key(
        str(metadata.get("file") or ""),
        str(metadata.get("section_number") or ""),
        str(record["content_hash"]),
    )


def _section_label(file_name: str, section: str) -> str:
    return f"{file_name} §{section}" if section else file_name


def _changed_sections(
    chunks: list[PolicyChunk], old_records: list[dict[str, Any]]
) -> list[str]:
    from collections import Counter

    old_keys = Counter(_record_key(record) for record in old_records)
    changed = []
    for chunk in chunks:
        key = _chunk_key(
            str(chunk.metadata.get("file") or ""),
            str(chunk.metadata.get("section_number") or ""),
            str(chunk.metadata["content_hash"]),
        )
        if old_keys[key]:
            old_keys[key] -= 1
        else:
            changed.append(_section_label(key[0], key[1]))
    for record in old_records:
        key = _record_key(record)
        if old_keys[key]:
            old_keys[key] -= 1
            changed.append(_section_label(key[0], key[1]))
    return sorted(set(changed))


def _changed_rule_details(
    chunks: list[PolicyChunk], old_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return verbatim old/new chunk text and a unified diff per changed section."""
    from collections import defaultdict

    old_by_section: dict[tuple[str, str], list[str]] = defaultdict(list)
    new_by_section: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in old_records:
        metadata = record.get("metadata") or {}
        key = (
            str(metadata.get("file") or ""),
            str(metadata.get("section_number") or ""),
        )
        text = str(record.get("text") or "")
        if text and text not in old_by_section[key]:
            old_by_section[key].append(text)
    for chunk in chunks:
        key = (
            str(chunk.metadata.get("file") or ""),
            str(chunk.metadata.get("section_number") or ""),
        )
        if chunk.text and chunk.text not in new_by_section[key]:
            new_by_section[key].append(chunk.text)

    changes = []
    for file_name, section in sorted(set(old_by_section) | set(new_by_section)):
        old_text = "\n".join(sorted(old_by_section.get((file_name, section), [])))
        new_text = "\n".join(sorted(new_by_section.get((file_name, section), [])))
        if old_text == new_text:
            continue
        change_type = (
            "added" if not old_text else "removed" if not new_text else "modified"
        )
        diff = list(unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="previous",
            tofile="updated",
            lineterm="",
        ))
        changes.append({
            "document": file_name,
            "section": section,
            "change_type": change_type,
            "previous_text": old_text,
            "updated_text": new_text,
            "diff": diff,
        })
    return changes


def _append_changelog_version(
    policies_dir: Path, policy_version: str, changed_sections: Iterable[str]
) -> bool:
    path = policies_dir / "CHANGELOG.md"
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot record policy version {policy_version}: {path.name} is missing"
        )
    text = path.read_text(encoding="utf-8")
    if re.search(
        rf"(?im)^##\s+.*\b{re.escape(policy_version)}\b",
        text,
    ):
        return False
    sections = sorted(set(changed_sections))
    if sections:
        detail = "\n".join(f"- {section}" for section in sections)
    else:
        detail = "- No source chunks changed in the indexed policy corpus."
    entry = (
        f"\n\n## Policy version {policy_version}\n\n"
        f"Effective date: {date.today().isoformat()}\n\n"
        f"Changed sections:\n{detail}\n"
    )
    path.write_text(text.rstrip() + entry, encoding="utf-8")
    return True


def _price_update(
    *,
    embedding_tokens: int,
    wall_seconds: float,
    pricing_path: str | Path | None,
) -> dict[str, Any]:
    pricing = load_pricing(
        pricing_path or ROOT / "config" / "pricing.yaml", enforce=False
    )
    embedding_rate = pricing.get("embeddings", {}).get("input_per_1m_tokens_usd")
    host_hourly = pricing.get("infra", {}).get("host_hourly_usd")
    fx = pricing.get("usd_to_inr")
    embedding_cost = (
        embedding_tokens / 1_000_000 * float(embedding_rate)
        if isinstance(embedding_rate, (int, float)) else None
    )
    host_cost = (
        wall_seconds / 3600 * float(host_hourly)
        if isinstance(host_hourly, (int, float)) else None
    )
    total_cost = (
        embedding_cost + host_cost
        if embedding_cost is not None and host_cost is not None else None
    )
    fx_value = float(fx) if isinstance(fx, (int, float)) and fx > 0 else None
    reportable = not bool(
        pricing.get("_placeholder_pricing")
        or pricing.get("_placeholder_paths")
        or pricing.get("test_only")
    )
    return {
        "embedding_cost_usd": embedding_cost if embedding_cost is not None else "TBD",
        "host_cost_usd": host_cost if host_cost is not None else "TBD",
        "total_cost_usd": total_cost if total_cost is not None else "TBD",
        "total_cost_inr": (
            total_cost * fx_value if total_cost is not None and fx_value is not None
            else "TBD"
        ),
        "cost_display": (
            fmt_money(total_cost * fx_value, total_cost)
            if total_cost is not None and fx_value is not None else "TBD"
        ),
        "usd_to_inr": fx_value if fx_value is not None else "TBD",
        "embedding_rate_usd_per_1m_tokens": (
            float(embedding_rate) if isinstance(embedding_rate, (int, float)) else "TBD"
        ),
        "host_hourly_usd": (
            float(host_hourly) if isinstance(host_hourly, (int, float)) else "TBD"
        ),
        "allocation_method": (
            "embedding_tokens * embeddings.input_per_1m_tokens_usd + "
            "measured host_seconds * infra.host_hourly_usd"
        ),
        "pricing_reportable": reportable,
        "test_only": bool(pricing.get("test_only")),
        "pricing_notice": (
            "TEST-ONLY — NOT REPORTABLE" if pricing.get("test_only")
            else "TBD — approved list prices and FX are required"
            if not reportable else ""
        ),
    }


def update_index(
    policies_dir: str | Path,
    *,
    persist_dir: str | Path = ROOT / "out" / "chroma",
    policy_version: str = "v1.0",
    source_policy_version: str | None = None,
    batch_size: int = 64,
    max_tokens: int = 350,
    overlap_tokens: int = 60,
    pricing_path: str | Path | None = None,
    policy_facts_db_path: str | Path | None = None,
    cost_output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Incrementally update a versioned index, reusing unchanged vectors."""
    from collections import Counter, defaultdict, deque

    started = time.perf_counter()
    policies_dir = Path(policies_dir)
    paths = sorted(policies_dir.rglob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown policy documents found in {policies_dir}")

    chunks = [
        chunk
        for path in paths
        for chunk in split_policy_file(
            path,
            policy_version=policy_version,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
    ]
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    target_name = _collection_name(policy_version)
    try:
        target_collection = client.get_collection(target_name)
    except Exception:
        target_collection = None

    source_collection = target_collection
    source_name = target_name
    if source_collection is None and source_policy_version:
        source_name = _collection_name(source_policy_version)
        try:
            source_collection = client.get_collection(source_name)
        except Exception:
            source_collection = None
    old_records = _existing_records(source_collection) if source_collection else []
    rule_changes = _changed_rule_details(chunks, old_records)

    # Record a bumped version in the policy corpus before indexing its changelog.
    changelog_added = _append_changelog_version(
        policies_dir, policy_version, _changed_sections(chunks, old_records)
    )
    if changelog_added:
        chunks = [
            chunk
            for path in sorted(policies_dir.rglob("*.md"))
            for chunk in split_policy_file(
                path,
                policy_version=policy_version,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
        ]

    old_by_key: dict[tuple[str, str, str], deque] = defaultdict(deque)
    for record in old_records:
        old_by_key[_record_key(record)].append(record)

    matched: list[tuple[PolicyChunk, dict[str, Any]]] = []
    unmatched_new: list[PolicyChunk] = []
    used_old_ids: set[str] = set()
    same_collection = source_collection is not None and source_name == target_name
    for chunk in chunks:
        key = _chunk_key(
            str(chunk.metadata.get("file") or ""),
            str(chunk.metadata.get("section_number") or ""),
            str(chunk.metadata["content_hash"]),
        )
        if old_by_key[key]:
            record = old_by_key[key].popleft()
            used_old_ids.add(record["id"])
            if same_collection:
                # Keep the ID stable when only offsets/metadata moved.
                chunk.id = record["id"]
            matched.append((chunk, record))
        else:
            unmatched_new.append(chunk)

    unmatched_old = [record for record in old_records if record["id"] not in used_old_ids]
    sections_refreshed = {
        (
            str(record["metadata"].get("file") or ""),
            str(record["metadata"].get("section_number") or ""),
        )
        for record in unmatched_old
    }
    sections_refreshed.update(
        (
            str(chunk.metadata.get("file") or ""),
            str(chunk.metadata.get("section_number") or ""),
        )
        for chunk in unmatched_new
    )
    old_counts = Counter(
        (
            str(record["metadata"].get("file") or ""),
            str(record["metadata"].get("section_number") or ""),
        )
        for record in unmatched_old
    )
    new_counts = Counter(
        (
            str(chunk.metadata.get("file") or ""),
            str(chunk.metadata.get("section_number") or ""),
        )
        for chunk in unmatched_new
    )
    changed_count = sum(min(count, new_counts[section]) for section, count in old_counts.items())
    added_count = max(0, len(unmatched_new) - changed_count)
    removed_count = max(0, len(unmatched_old) - changed_count)
    old_changed_ids = [record["id"] for record in unmatched_old]

    # Invalidate before mutating the index. A failed update may lose cache reuse,
    # but can never leave an old answer eligible after the corpus changes.
    from ParchiAi.cache import invalidate_chunks

    invalidated_count = invalidate_chunks(old_changed_ids) if old_changed_ids else 0

    if target_collection is None:
        target_collection = client.create_collection(
            target_name, metadata={"hnsw:space": "cosine"}
        )

    if same_collection and matched:
        target_collection.update(
            ids=[chunk.id for chunk, _ in matched],
            metadatas=[chunk.metadata for chunk, _ in matched],
        )

    if unmatched_old and same_collection:
        target_collection.delete(ids=old_changed_ids)

    reused_vectors = 0
    if not same_collection and matched:
        transferable = [
            (chunk, record) for chunk, record in matched
            if record.get("embedding") is not None
        ]
        for offset in range(0, len(transferable), batch_size):
            batch = transferable[offset : offset + batch_size]
            target_collection.upsert(
                ids=[chunk.id for chunk, _ in batch],
                documents=[chunk.text for chunk, _ in batch],
                metadatas=[chunk.metadata for chunk, _ in batch],
                embeddings=[record["embedding"] for _, record in batch],
            )
            reused_vectors += len(batch)

    embedding_tokens = sum(_token_count(chunk.text) for chunk in unmatched_new)
    for offset in range(0, len(unmatched_new), batch_size):
        batch = unmatched_new[offset : offset + batch_size]
        vectors = embed([chunk.text for chunk in batch])
        target_collection.upsert(
            ids=[chunk.id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=vectors,
        )

    facts_path = Path(
        policy_facts_db_path
        or os.getenv("PARCHIAI_POLICY_FACTS_DB")
        or ROOT / "out" / "policy_facts.sqlite"
    )
    from ParchiAi.policy_tables import (
        build_policy_facts,
        policy_facts_version_exists,
        refresh_policy_facts,
    )

    if not same_collection or not policy_facts_version_exists(
        facts_path, policy_version
    ):
        fact_count = build_policy_facts(
            chunks, policy_version=policy_version, db_path=facts_path
        )
    else:
        refresh_chunks = [
            chunk for chunk in chunks
            if (
                str(chunk.metadata.get("file") or ""),
                str(chunk.metadata.get("section_number") or ""),
            ) in sections_refreshed
        ]
        affected_ids = old_changed_ids + [chunk.id for chunk in unmatched_new]
        fact_count = refresh_policy_facts(
            refresh_chunks,
            affected_chunk_ids=affected_ids,
            affected_sections=sections_refreshed,
            policy_version=policy_version,
            db_path=facts_path,
        )

    wall_seconds = time.perf_counter() - started
    pricing = _price_update(
        embedding_tokens=embedding_tokens,
        wall_seconds=wall_seconds,
        pricing_path=pricing_path,
    )
    result = {
        "policy_version": policy_version,
        "source_policy_version": source_policy_version or policy_version,
        "collection": target_name,
        "source_collection": source_name if old_records else None,
        "chunk_count": int(target_collection.count()),
        "chunks_total": len(chunks),
        "chunks_unchanged": len(matched),
        "chunks_changed": changed_count,
        "chunks_added": added_count,
        "chunks_removed": removed_count,
        "chunks_reembedded": len(unmatched_new),
        "chunks_reused": len(matched),
        "vectors_reused": reused_vectors if not same_collection else len(matched),
        "sections_refreshed": [
            _section_label(file_name, section)
            for file_name, section in sorted(sections_refreshed)
        ],
        "rule_changes": rule_changes,
        "cache_entries_invalidated": int(invalidated_count),
        "embedding_tokens": embedding_tokens,
        "embedding_token_source": "estimated",
        "policy_fact_count": fact_count,
        "policy_facts_db": str(facts_path),
        "changelog_updated": changelog_added,
        "wall_seconds": wall_seconds,
        "host_seconds": wall_seconds,
        **pricing,
    }
    output = Path(cost_output_path) if cost_output_path else ROOT / "out" / "update_cost.json"
    result["update_cost_path"] = str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    client.close()
    return result


def _sentence_transformers_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False
