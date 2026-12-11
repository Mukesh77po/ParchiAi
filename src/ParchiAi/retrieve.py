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
LOW_CONFIDENCE_THRESHOLD = 0.35


def configure_retriever(persist_dir: str | Path | None = None) -> None:
    """Configure the local index location; primarily useful for fixture checks."""
    global _persist_dir, _collections
    if persist_dir is not None:
        _persist_dir = Path(persist_dir)
        _collections = {}


def _get_collection(policy_version: str):
    name = _collection_name(policy_version)
    if name not in _collections:
        client = chromadb.PersistentClient(path=str(_persist_dir))
        try:
            _collections[name] = client.get_collection(name)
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
        n_results=min(top_k, count),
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
    best_score = chunks[0].score if chunks else None
    low_confidence = best_score is None or best_score < LOW_CONFIDENCE_THRESHOLD
    if ledger is not None:
        ledger.last_signals["retrieve_low_confidence"] = low_confidence
        ledger.record(
            "retrieve",
            units=0,
            unit_name="chunks",
            token_source="n/a",
            meta={"low_confidence": low_confidence, "best_score": best_score},
        )
    if low_confidence:
        return []
    return chunks
