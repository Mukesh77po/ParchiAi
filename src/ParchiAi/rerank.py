"""OWNER: A — local cross-encoder reranking, loaded once per process."""
from __future__ import annotations

import os
import re
from typing import Any

from ParchiAi.config import ROOT, load_pricing, load_settings
from ParchiAi.types import Chunk

_cross_encoder: Any = None
_cross_encoder_model: str | None = None
_active_profile = os.getenv("PROFILE", "optimized")
_enabled = bool(
    load_settings().get("profiles", {}).get(_active_profile, {}).get("rerank", True)
)


def configure_reranker(*, enabled: bool = True, model: str | None = None) -> None:
    global _enabled, _cross_encoder_model, _cross_encoder
    _enabled = enabled
    if model and model != _cross_encoder_model:
        _cross_encoder_model = model
        _cross_encoder = None


def _configured_model() -> str:
    if _cross_encoder_model:
        return _cross_encoder_model
    pricing = load_pricing(ROOT / "config" / "pricing.yaml", enforce=False)
    return str(pricing.get("reranker", {}).get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    try:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(
            _configured_model(),
            automodel_args={"local_files_only": os.getenv("OFFLINE") == "1"},
        )
    except (ImportError, OSError, RuntimeError):
        # A deterministic lexical fallback keeps fixture checks offline. The
        # ingestion/retrieval metadata still identifies the fallback explicitly.
        _cross_encoder = False
    return _cross_encoder


def warm_reranker() -> dict[str, Any]:
    """Explicit startup hook for the single cached cross-encoder."""
    model = _get_cross_encoder()
    if model is False:
        return {"loaded": False, "backend": "lexical-fallback"}
    return {"loaded": True, "backend": "sentence-transformers-cross-encoder",
            "model": _configured_model()}


def _lexical_score(query: str, text: str) -> float:
    query_terms = set(re.findall(r"[\w₹]+", query.casefold()))
    text_terms = set(re.findall(r"[\w₹]+", text.casefold()))
    return len(query_terms & text_terms) / max(1, len(query_terms))


def rerank(query: str, chunks: list[Chunk], keep: int, ledger) -> list[Chunk]:
    if not chunks:
        if ledger is not None:
            ledger.record(
                "rerank", units=0, unit_name="query/1k",
                token_source="n/a", meta={"enabled": bool(_enabled), "empty_input": True},
            )
        return []
    if keep is False or keep is None or keep <= 0 or not _enabled:
        if ledger is not None:
            ledger.record(
                "rerank", units=0, unit_name="query/1k",
                token_source="n/a", meta={"enabled": False},
            )
        return chunks
    cross_encoder = _get_cross_encoder()
    if cross_encoder is False:
        scores = [_lexical_score(query, chunk.text) for chunk in chunks]
        backend = "lexical-fallback"
    else:
        scores = [float(score) for score in cross_encoder.predict(
            [(query, chunk.text) for chunk in chunks]
        )]
        backend = "sentence-transformers-cross-encoder"
    ranked = [
        Chunk(text=chunk.text, metadata=chunk.metadata, score=score, id=chunk.id)
        for chunk, score in sorted(zip(chunks, scores), key=lambda item: item[1], reverse=True)
    ][:keep]
    if ledger is not None:
        ledger.record(
            "rerank",
            units=1 if chunks else 0,
            unit_name="query/1k",
            token_source="n/a",
            meta={"backend": backend, "reranked_chunks": len(chunks)},
        )
    return ranked
