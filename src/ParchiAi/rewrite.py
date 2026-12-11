"""OWNER: B — bounded standalone-query rewrite through the recorded LLM wrapper."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from ParchiAi import llm


_ELLIPTICAL = re.compile(
    r"^\s*(?:and\b|what about\b|how about\b|for\b|there\b|then\b|same\b)",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(r"\b(?:uncertain|not sure|cannot determine|low confidence)\b", re.I)


def should_rewrite(query: str, entities: dict[str, Any] | None = None) -> bool:
    entities = entities or {}
    try:
        turn_count = int(entities.get("_turn_count", entities.get("turn_count", 0)))
    except (TypeError, ValueError):
        turn_count = 0
    return turn_count > 1 or bool(_ELLIPTICAL.search(query))


def rewrite(query, entities, ledger):
    """Rewrite follow-ups only; failures and uncertain output return the raw query."""
    raw_query = str(query or "")
    entity_dict = dict(entities or {})
    if not should_rewrite(raw_query, entity_dict):
        return raw_query

    # Deliberately provide entity slots and the current utterance only, never
    # the full transcript. This keeps rewrite bounded and protects unrelated turns.
    prompt_data = {
        "current_utterance": raw_query,
        "resolved_entities": {
            key: value for key, value in entity_dict.items()
            if not str(key).startswith("_") and value is not None
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the employee's current utterance as one standalone "
                "reimbursement-policy question. Use only supplied entity slots. "
                "Do not answer it. Return only the question, or an empty string "
                "if the intent is unclear."
            ),
        },
        {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False)},
    ]
    started = time.perf_counter()
    usage: dict[str, Any] = {}
    token_source = "estimated"
    replayed = False
    error_name: str | None = None
    try:
        response = llm.chat(messages, model="small", temperature=0.0, max_tokens=60)
        usage = dict(response.usage or {})
        token_source = response.token_source
        replayed = bool(getattr(response, "replayed", False))
        rewritten = str(response.content or "").strip().strip('"')
        if not rewritten or _UNCERTAIN.search(rewritten) or len(rewritten) > 500:
            rewritten = raw_query
            low_confidence = True
        else:
            low_confidence = False
    except Exception as exc:  # Rewrite must never block the user's turn.
        rewritten = raw_query
        low_confidence = True
        error_name = type(exc).__name__
    latency_ms = (time.perf_counter() - started) * 1000.0
    if ledger is not None and hasattr(ledger, "record"):
        ledger.record(
            "rewrite",
            model="small",
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            units=(
                int(usage.get("prompt_tokens", 0) or 0)
                + int(usage.get("completion_tokens", 0) or 0)
            ),
            unit_name="tokens",
            latency_ms=latency_ms,
            token_source=token_source,
            meta={
                "rewritten": rewritten != raw_query,
                "low_confidence": low_confidence,
                "error": error_name,
                "max_output_tokens": 60,
                "replayed": replayed,
            },
        )
    return rewritten or raw_query
