"""OWNER: A — heading-aware policy ingestion into persistent Chroma."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from ParchiAi.config import ROOT, load_pricing
from ParchiAi.llm import _estimate_tokens, embed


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
    return result


def _sentence_transformers_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False
