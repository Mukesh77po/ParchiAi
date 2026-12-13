"""Conservative deterministic answers for exact, structured policy lookups."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from ParchiAi.policy_tables import lookup_policy_fact
from ParchiAi.types import Chunk

_CONDITION_RE = re.compile(
    r"\b(if|unless|exception|instead|when|while|only|above|below|"
    r"partial|weekend|compare|compared|extra[\s-]+night|not|within|whether|"
    r"claimable|eligible|fully|does\s+this|is\s+this|is\s+it|all\s+of\s+that)\b",
    re.IGNORECASE,
)
_LOOKUP_RE = re.compile(
    r"\b(cap|limit|maximum|rate|per diem|how much|amount|what is|what's)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_LOOKUP_RE = re.compile(
    r"^\s*(?:(?:and\s+)?(?:what|how)\s+about|and)\s+(?:the\s+)?"
    r"(?:meals?|food|dinner|lunch|breakfast|per[\s-]?diem|"
    r"hotels?|accommodation|lodging|rooms?)\s*[?.!]*$",
    re.IGNORECASE,
)
_TIER_RE = re.compile(r"([123])")
_TOPIC_TERMS = {
    "hotel_cap_per_night": ("hotel", "accommodation", "lodging", "nightly"),
    "meal_per_diem": ("meal", "meals", "per diem", "food", "dinner", "lunch"),
}


@dataclass
class Tier0Answer:
    answer: str
    citation: str
    topic: str
    fact: dict[str, Any]
    retrieved_chunk: Chunk
    latency_ms: float


def _tier_key(value: Any) -> str | None:
    match = _TIER_RE.search(str(value or ""))
    return f"tier_{match.group(1)}" if match else None


def _topic_candidates(message: str, intent: str | None) -> list[str]:
    lowered = message.casefold()
    candidates = [
        topic for topic, terms in _TOPIC_TERMS.items()
        if any(term in lowered for term in terms)
    ]
    if not candidates and intent in {"accommodation", "meal"}:
        candidates = [
            "hotel_cap_per_night" if intent == "accommodation" else "meal_per_diem"
        ]
    return list(dict.fromkeys(candidates))


def _is_pure_lookup(
    message: str,
    intent: str | None,
    entities: dict[str, Any],
    missing_slots: list[str],
) -> str | None:
    lookup_signal = (
        _LOOKUP_RE.search(message)
        or _ELLIPTICAL_LOOKUP_RE.fullmatch(message)
    )
    if missing_slots or _CONDITION_RE.search(message) or not lookup_signal:
        return None
    candidates = _topic_candidates(message, intent)
    if len(candidates) != 1:
        return None
    if entities.get("grade") not in {"L1", "L2", "L3", "L4"}:
        return None
    if entities.get("city_tier") is None or _tier_key(entities["city_tier"]) is None:
        return None
    topic = candidates[0]
    if topic not in {"hotel_cap_per_night", "meal_per_diem"}:
        return None
    grade_mentions = {
        value.upper()
        for value in re.findall(r"\bL[1-4]\b", message, re.IGNORECASE)
    }
    if grade_mentions and (
        len(grade_mentions) != 1
        or next(iter(grade_mentions)) != str(entities["grade"]).upper()
    ):
        return None
    explicit_tiers = {
        f"tier_{value}"
        for value in re.findall(r"\btier[- ]?([123])\b", message, re.IGNORECASE)
    }
    if explicit_tiers and (
        len(explicit_tiers) != 1
        or next(iter(explicit_tiers)) != _tier_key(entities["city_tier"])
    ):
        return None
    return topic


def _value_in_text(value: Any, text: str) -> bool:
    value_text = str(value).strip()
    digits = re.sub(r"\D", "", value_text)
    if digits:
        text_without_grouping = text.replace(",", "")
        return re.search(rf"(?<!\d){re.escape(digits)}(?!\d)", text_without_grouping) is not None
    return value_text.casefold() in text.casefold()


def _render(topic: str, fact: dict[str, Any], entities: dict[str, Any]) -> str | None:
    try:
        amount = float(str(fact["value"]).replace(",", ""))
    except (KeyError, TypeError, ValueError):
        return None
    if not amount.is_integer():
        amount_text = f"{amount:,.2f}".rstrip("0").rstrip(".")
    else:
        amount_text = f"{int(amount):,}"
    grade = str(entities["grade"]).upper()
    tier_num = _TIER_RE.search(str(entities["city_tier"]))
    if not tier_num:
        return None
    tier = f"Tier-{tier_num.group(1)}"
    citation = f"[{fact['file']} §{fact['section']}]"
    if topic == "hotel_cap_per_night" and fact.get("unit") == "INR":
        return (
            f"The hotel reimbursement cap for {grade} in {tier} is "
            f"₹{amount_text} each eligible night. {citation}"
        )
    if topic == "meal_per_diem" and fact.get("unit") == "INR":
        return (
            f"The full-day meal per diem for {grade} in {tier} is "
            f"₹{amount_text}. {citation}"
        )
    return None


def try_answer(
    message: str,
    intent: str | None,
    entities: dict[str, Any],
    missing_slots: list[str],
    policy_version: str,
    top_k: int,
    ledger,
    retrieve_fn: Callable[[str, str, int, Any], list[Chunk]],
    *,
    db_path=None,
) -> Tier0Answer | None:
    """Return a Tier-0 answer only when a table row is found and RAG-grounded."""
    started = time.perf_counter()
    topic = _is_pure_lookup(message, intent, entities, missing_slots)
    if topic is None:
        return None
    keys = {
        "city_tier": _tier_key(entities["city_tier"]),
        "grade": str(entities["grade"]).upper(),
    }
    fact = lookup_policy_fact(topic, keys, policy_version, db_path=db_path)
    if fact is None:
        return None

    # Retrieval is deliberately part of this route. No structured answer is
    # returned unless the indexed source chunk carries the exact table value.
    try:
        chunks = retrieve_fn(message, policy_version, max(1, int(top_k)), ledger)
    except Exception:
        return None
    matched = next(
        (
            chunk for chunk in chunks
            if chunk.id == fact.get("chunk_id")
            and (chunk.metadata or {}).get("file") == fact.get("file")
            and str((chunk.metadata or {}).get("section_number")) == str(fact.get("section"))
            and _value_in_text(fact.get("value"), chunk.text)
        ),
        None,
    )
    if matched is None:
        return None
    answer = _render(topic, fact, entities)
    if not answer:
        return None
    citation = f"{fact['file']} §{fact['section']}"
    latency_ms = (time.perf_counter() - started) * 1000
    if ledger is not None:
        ledger.record(
            "generate",
            input_tokens=0,
            output_tokens=0,
            units=0,
            unit_name="tokens",
            token_source="n/a",
            latency_ms=latency_ms,
            meta={
                "route": "tier0",
                "topic": topic,
                "policy_fact_file": fact["file"],
                "policy_fact_section": fact["section"],
                "policy_fact_chunk_id": fact["chunk_id"],
                "grounded_in_retrieved_chunk": True,
            },
        )
        ledger.record(
            "verify",
            units=0,
            unit_name="checks",
            token_source="n/a",
            meta={
                "route": "tier0",
                "passed": True,
                "refused": False,
                "reasons": [],
            },
        )
    return Tier0Answer(
        answer=answer,
        citation=citation,
        topic=topic,
        fact=fact,
        retrieved_chunk=matched,
        latency_ms=latency_ms,
    )
