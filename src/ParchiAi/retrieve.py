"""OWNER: A — policy-version-scoped Chroma retrieval."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chromadb

from ParchiAi.config import ROOT, load_settings
from ParchiAi.llm import _normalized_terms, embed
from ParchiAi.types import Chunk
from ParchiAi.ingest import _collection_name

_persist_dir: Path = Path(os.getenv("PARCHIAI_CHROMA_PATH", ROOT / "out" / "chroma"))
_collections: dict[str, Any] = {}
_client: Any | None = None
LOW_CONFIDENCE_THRESHOLD = 0.35
_QUERY_GENERIC = {
    "a", "an", "and", "are", "as", "at", "be", "been", "business", "busines",
    "by", "can", "claim", "company", "cost", "do", "does", "employee", "expense",
    "expenses", "for", "from", "get", "give", "have", "how", "i", "in", "is",
    "it", "limit", "maximum", "may", "me", "my", "need", "of", "on", "or",
    "our", "per", "policy", "reimburse", "reimburs", "reimbursement", "should",
    "the", "their", "this", "to", "trip", "use", "what", "when", "which", "with",
    "would", "year", "annual", "daily", "night", "hotel", "room", "tier", "city",
    "travel", "travell", "airfare", "amount", "cap", "grade", "northwind",
}


def _specific_query_terms(query: str) -> set[str]:
    return {
        term for term in _normalized_terms(query)
        if len(term) >= 3 and term not in _QUERY_GENERIC and not term.isdigit()
    }


def configure_retriever(persist_dir: str | Path | None = None) -> None:
    """Configure the local index location; primarily useful for fixture checks."""
    global _persist_dir
    if persist_dir is not None:
        requested = Path(persist_dir)
        if requested != _persist_dir:
            close_retriever()
            _persist_dir = requested


def close_retriever() -> None:
    """Close the persistent Chroma client; useful for isolated temporary indexes."""
    global _client, _collections
    _collections = {}
    if _client is not None:
        _client.close()
        _client = None


def _get_collection(policy_version: str):
    global _client
    name = _collection_name(policy_version)
    if name not in _collections:
        if _client is None:
            _client = chromadb.PersistentClient(path=str(_persist_dir))
        try:
            _collections[name] = _client.get_collection(name)
        except Exception as error:
            raise FileNotFoundError(
                f"Policy index {name!r} not found at {_persist_dir}; build it first"
            ) from error
    return _collections[name]


def retrieve(query: str, policy_version: str, top_k: int, ledger) -> list[Chunk]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    query_vector = embed([query])[0]
    if ledger is not None:
        ledger.record(
            "embed_query",
            units=1,
            unit_name="query/1k",
            token_source="n/a",
            meta={"backend": os.getenv("PARCHIAI_EMBEDDING_BACKEND", "sentence-transformers")},
        )

    collection = _get_collection(policy_version)
    count = collection.count()
    if count == 0:
        if ledger is not None:
            ledger.last_signals["retrieve_low_confidence"] = True
            ledger.record("retrieve", units=0, unit_name="chunks", token_source="n/a",
                          meta={"low_confidence": True, "reason": "empty_index"})
        return []
    result = collection.query(
        query_embeddings=[query_vector],
        # Dense over-fetch followed by hybrid ranking avoids dropping a
        # policy section just outside Chroma's vector-only top-k.
        n_results=min(max(top_k * 4, top_k), count),
        where={"policy_version": policy_version},
        include=["documents", "metadatas", "distances"],
    )
    docs = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    ids = (result.get("ids") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    chunks = [
        Chunk(
            text=document,
            metadata=metadata or {},
            score=1.0 - float(distance),
            id=chunk_id,
        )
        for document, metadata, chunk_id, distance in zip(docs, metadatas, ids, distances)
        if (metadata or {}).get("policy_version") == policy_version
    ]
    query_terms = set(_normalized_terms(query))
    if query_terms:
        for chunk in chunks:
            document_terms = set(_normalized_terms(chunk.text))
            lexical = len(query_terms & document_terms) / len(query_terms)
            # Hybrid lexical+dense ranking improves exact policy terminology
            # while retaining Chroma's vector similarity as the primary signal.
            chunk.score = 0.65 * float(chunk.score or 0.0) + 0.35 * lexical
        chunks.sort(key=lambda item: float(item.score or 0.0), reverse=True)
    chunks = chunks[:top_k]
    chunk_trace = [
        {
            "id": chunk.id,
            "file": (chunk.metadata or {}).get("file"),
            "section": (chunk.metadata or {}).get("section_number"),
        }
        for chunk in chunks
    ]
    if ledger is not None:
        ledger.last_signals["retrieved_chunks"] = chunk_trace
        ledger.last_signals["retrieved_ids"] = [
            item["id"] for item in chunk_trace if item.get("id") is not None
        ]
    best_score = chunks[0].score if chunks else None
    best_document_terms = set(_normalized_terms(chunks[0].text)) if chunks else set()
    missing_specific_terms = sorted(
        _specific_query_terms(query) - best_document_terms
    )
    low_confidence = (
        best_score is None
        or best_score < LOW_CONFIDENCE_THRESHOLD
    )
    if ledger is not None:
        ledger.last_signals["retrieve_low_confidence"] = low_confidence
        ledger.last_signals["missing_specific_terms"] = missing_specific_terms
        if low_confidence:
            ledger.last_signals["nearest_sections"] = [
                {
                    "file": chunk.metadata.get("file"),
                    "doc_id": chunk.metadata.get("doc_id"),
                    "section_number": chunk.metadata.get("section_number"),
                    "score": chunk.score,
                }
                for chunk in chunks[:3]
            ]
        ledger.record(
            "retrieve",
            units=0,
            unit_name="chunks",
            token_source="n/a",
            meta={
                "low_confidence": low_confidence,
                "best_score": best_score,
                "missing_specific_terms": missing_specific_terms,
            },
        )
    if low_confidence:
        return []
    return chunks
