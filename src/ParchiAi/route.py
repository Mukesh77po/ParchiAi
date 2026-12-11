"""OWNER: A — auditable rules-only small/large model routing."""
from __future__ import annotations

import logging
import json
import re
from typing import Any
from datetime import datetime, timezone
from pathlib import Path

from ParchiAi.config import ROOT, resolve_profile
from ParchiAi.types import Chunk, RouteDecision

logger = logging.getLogger(__name__)

_DOMAIN_PATTERNS = {
    "accommodation": r"\bhotel|accommodation|lodging|room|stay|nightly\b",
    "travel": r"\bflight|airfare|travel|airport|train|booking\b",
    "meals": r"\bmeal|food|dinner|lunch|breakfast|per diem\b",
    "local_conveyance": r"\bcommute|taxi|cab|kilomet(er|re)|two.wheeler|traffic\b",
    "medical": r"\bmedical|dental|vision|prescription|opd\b",
    "learning": r"\btraining|course|certification|learning\b",
    "relocation": r"\brelocation|moving|move house\b",
    "remote_work": r"\bremote work|internet|phone allowance|furniture\b",
    "approvals": r"\bapproval matrix|people operations|approval threshold\b",
}
_EXCEPTION_RE = re.compile(
    r"\b(exception|override|over.?cap|waiv(?:e|er)|unless|"
    r"is it allowed if|can i still|outside the policy|special approval)\b",
    re.IGNORECASE,
)


def _as_config(profile: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(profile, dict):
        return str(profile.get("_profile_name") or profile.get("name") or "optimized"), dict(profile)
    return profile, resolve_profile(profile)


def _chunk_value(chunk: Any, key: str, default=None):
    if isinstance(chunk, Chunk):
        return getattr(chunk, key, default) if key != "metadata" else chunk.metadata
    if isinstance(chunk, dict):
        return chunk.get(key, default)
    return default


def _number_conflict(chunks: list[Any]) -> bool:
    if len(chunks) < 2:
        return False
    for index, left in enumerate(chunks):
        left_text = str(_chunk_value(left, "text", ""))
        left_numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?", left_text))
        left_words = set(re.findall(r"[a-z]{3,}", left_text.casefold()))
        left_meta = _chunk_value(left, "metadata", {}) or {}
        for right in chunks[index + 1:]:
            right_text = str(_chunk_value(right, "text", ""))
            right_numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?", right_text))
            if not left_numbers or not right_numbers or left_numbers == right_numbers:
                continue
            right_words = set(re.findall(r"[a-z]{3,}", right_text.casefold()))
            right_meta = _chunk_value(right, "metadata", {}) or {}
            same_section = (
                left_meta.get("file") == right_meta.get("file")
                and left_meta.get("section_number") == right_meta.get("section_number")
            )
            lexical_overlap = len(left_words & right_words) / max(1, len(left_words | right_words))
            if same_section or lexical_overlap >= 0.35:
                return True
    return False


def _signals(message: str, signals: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    chunks = list(signals.get("chunks") or [])
    top_score = signals.get("rerank_top_score")
    if top_score is None and chunks:
        top_score = _chunk_value(chunks[0], "score")
    if isinstance(top_score, (int, float)) and float(top_score) < 0.45:
        reasons.append("rerank_top_score_below_0.45")

    if signals.get("conflicting_numbers") or signals.get("number_conflict") or _number_conflict(chunks):
        reasons.append("conflicting_numbers_across_chunks")

    if _EXCEPTION_RE.search(message):
        reasons.append("exception_or_override_intent")

    explicit_domains = set(signals.get("policy_domains") or [])
    for domain, pattern in _DOMAIN_PATTERNS.items():
        if re.search(pattern, message, re.IGNORECASE):
            explicit_domains.add(domain)
    if len(explicit_domains) >= 2:
        reasons.append("multiple_policy_domains")

    entities = signals.get("entities") or {}
    turn_index = signals.get("turn_index")
    first_turn = signals.get("first_turn", turn_index == 1)
    resolved = any(value not in (None, "", [], {}) for value in entities.values())
    if first_turn and not resolved:
        reasons.append("first_turn_no_resolved_entities")

    if signals.get("grounding_failed"):
        reasons.append("failed_grounding_check")
    return reasons


def decide(profile, signals) -> RouteDecision:
    """Choose a model from profile and explicit logged escalation signals."""
    profile_name, config = _as_config(profile)
    signals = dict(signals or {})
    message = str(signals.get("message") or signals.get("query") or "")
    reasons = _signals(message, signals)

    configured_model = str(config.get("model", "large"))
    escalation_model = str(config.get("escalation_model", "large"))
    routing_enabled = bool(config.get("router", False))
    disabled = set(config.get("_disabled", []))
    if profile_name in {"baseline", "baseline_mid", "baseline_frontier"}:
        routing_enabled = False

    if not routing_enabled:
        selected = (
            "large"
            if profile_name == "optimized" and disabled.intersection({"router", "no_router"})
            else configured_model
        )
    elif reasons:
        selected = escalation_model
    else:
        selected = configured_model

    escalated = selected != configured_model
    decision = RouteDecision(
        model_ref=selected,
        escalated=escalated,
        reasons=reasons,
        meta={
            "profile": profile_name,
            "router_enabled": routing_enabled,
            "signals": reasons,
            "top_score": signals.get("rerank_top_score"),
        },
    )
    logger.info(
        "model_route",
        extra={
            "profile": profile_name,
            "model_ref": selected,
            "escalated": escalated,
            "routing_signals": reasons,
        },
    )
    try:
        events_path = ROOT / "out" / "routing_events.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "created_at": datetime.now(timezone.utc).isoformat(),
                "profile": profile_name,
                "model_ref": selected,
                "escalated": escalated,
                "signals": reasons,
            }, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("routing_event_persist_failed")
    return decision
