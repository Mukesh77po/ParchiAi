"""OWNER: B — ordered, cost-instrumented RAG turn orchestration."""
from __future__ import annotations

import importlib
import os
import re
import time
import uuid
from types import SimpleNamespace
from typing import Any

from ParchiAi import cache, llm, memory
from ParchiAi.config import ROOT, load_pricing, load_settings, resolve_profile
from ParchiAi.ledger import TurnLedger
from ParchiAi.pii import enforce_rate_limit, prepare_message
from ParchiAi.security import (
    detect_prompt_injection,
    is_cross_user_request,
    profile_override_attempt,
)
from ParchiAi.types import PromptBundle, STAGES, TurnResult
from ParchiAi.verify import supporting_evidence

_GREETING_RE = re.compile(
    r"^\s*(?:(?:hi+|hello+|hey(?:\s+there)?|greetings|good\s+"
    r"(?:morning|afternoon|evening))[\s,!.?]*)+$",
    re.IGNORECASE,
)
_GREETING_WITH_COURTESY_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey(?:\s+there)?|greetings)[,\s]+"
    r"(?:how\s+are\s+you(?:\s+doing)?|how(?:'|’)s\s+it\s+going|"
    r"how\s+are\s+things|what(?:'|’)s\s+up)[\s,!.?]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^\s*(?:thanks|thank you|thanks a lot|thank you so much)[\s!.]*$",
    re.IGNORECASE,
)


def _smalltalk_reply(message: str) -> str | None:
    if (
        _GREETING_RE.fullmatch(message)
        or _GREETING_WITH_COURTESY_RE.fullmatch(message)
    ):
        return (
            "Hello! I'm doing well, thanks. I can help with reimbursement "
            "policies such as travel, hotel, and meal claims. What would you like to know?"
        )
    if _THANKS_RE.fullmatch(message):
        return (
            "You're welcome! Ask me any question about the reimbursement policy "
            "when you're ready."
        )
    return None


def _stage_namespace(stages=None):
    if stages is not None:
        return stages
    if os.getenv("STAGES", "real").casefold() == "fake":
        from tests.fakes import fake_stages

        return fake_stages()
    return SimpleNamespace(**{
        name: importlib.import_module(f"ParchiAi.{name}")
        for name in ("cache", "rewrite", "retrieve", "rerank", "context", "route", "generate", "verify")
    })


def _settings(profile: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    config = load_settings()
    profile_name = str(profile or os.getenv("PROFILE", "optimized")).casefold()
    profiles = config.get("profiles", {})
    if profile_name not in profiles:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {sorted(profiles)}")
    return profile_name, resolve_profile(profile_name, settings=config), config


def _active_policy_version(session_version: str | None, configured_version: str) -> str:
    """Honor a session's explicit version unless configuration has advanced it."""
    if not session_version:
        return configured_version
    stored_parts = tuple(int(value) for value in re.findall(r"\d+", session_version))
    active_parts = tuple(int(value) for value in re.findall(r"\d+", configured_version))
    if stored_parts and active_parts and active_parts > stored_parts:
        return configured_version
    return session_version


def _session_db_path():
    return os.getenv("PARCHIAI_SESSION_DB", str(memory.DB_PATH))


def _ledger(
    session_id: str,
    turn_id: str,
    turn_index: int,
    profile: str,
    policy_version: str,
    shadow: bool,
):
    kwargs = {"shadow": shadow}
    pricing_path = os.getenv("PARCHIAI_PRICING_PATH")
    if pricing_path:
        kwargs["pricing_path"] = pricing_path
    ledger_path = os.getenv("PARCHIAI_LEDGER_DB")
    if ledger_path:
        kwargs["db_path"] = ledger_path
    return TurnLedger(
        session_id,
        turn_id=turn_id,
        turn_index=turn_index,
        profile=profile,
        policy_version=policy_version,
        **kwargs,
    )


def _safe_intent(message: str, entities: dict[str, Any]) -> str | None:
    intent = entities.get("expense_type")
    if intent:
        return str(intent)
    return memory.extract_entities(message).get("expense_type")


def _needs_answer(message: str) -> bool:
    lowered = message.strip().casefold()
    return "?" in message or lowered.startswith(
        ("what ", "how ", "which ", "who ", "when ", "where ", "can i", "is ", "are ", "do i", "does ")
    )


def _context_only(message: str, entities: dict[str, Any]) -> bool:
    if _needs_answer(message):
        return False
    lowered = message.casefold()
    explicit = memory.extract_entities(message)
    if not any(explicit.get(slot) is not None for slot in ("city", "nights", "dates")):
        return False
    request_verbs = ("tell me", "what ", "how ", "can i", "should i", "is it", "do i", "may i")
    return not lowered.strip().startswith(request_verbs)


def _citations_from_chunks(chunks) -> list[str]:
    citations = []
    for chunk in chunks:
        filename = (chunk.metadata or {}).get("file")
        section = (chunk.metadata or {}).get("section_number")
        if filename and section is not None:
            citation = f"{filename} §{section}"
            if citation not in citations:
                citations.append(citation)
    return citations


def _weekend_hotel_rule(query: str, chunks) -> str | None:
    """Render the exact weekend lodging rule when the retrieved source contains it."""
    lowered = query.casefold()
    if "weekend" not in lowered or not any(
        term in lowered for term in ("hotel", "accommodation", "lodging", "night")
    ):
        return None
    for chunk in chunks:
        metadata = chunk.metadata or {}
        if (
            metadata.get("file") != "03_accommodation.md"
            or str(metadata.get("section_number")) != "3.2"
        ):
            continue
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text.strip())
            if sentence.strip()
        ]
        rule = next(
            (
                sentence for sentence in sentences
                if "weekend night" in sentence.casefold()
                and "total airfare" in sentence.casefold()
                and "manager approval before booking" in sentence.casefold()
            ),
            None,
        )
        if not rule:
            continue
        citation = f"[{metadata['file']} §{metadata['section_number']}]"
        attachment = next(
            (
                sentence for sentence in sentences
                if "airfare comparisons" in sentence.casefold()
                and "lodging folio" in sentence.casefold()
            ),
            None,
        )
        answer = f"{rule} {citation}"
        if attachment:
            answer += f" {attachment} {citation}"
        return answer
    return None


def _verify_trace(ledger) -> dict[str, Any] | None:
    for cost in reversed(getattr(ledger, "costs", [])):
        if cost.stage == "verify":
            return {
                "passed": cost.meta.get("passed"),
                "refused": cost.meta.get("refused"),
                "reasons": list(cost.meta.get("reasons") or []),
            }
    return None


def _append_profile_notice(answer: str, notice: str | None) -> str:
    if not notice or notice in answer:
        return answer
    return f"{answer.rstrip()}\n\n{notice}"


def _append_policy_version(answer: str, policy_version: str | None) -> str:
    version = str(policy_version or "v1.0").strip()
    marker = f"Policy version used: {version}."
    if marker in answer:
        return answer
    return f"{answer.rstrip()}\n\n{marker}"


_ROUTE_REASON_LABELS = {
    "rerank_top_score_below_0.45": "weak policy-evidence match",
    "conflicting_numbers_across_chunks": "conflicting policy values",
    "exception_or_override_intent": "exception or override question",
    "multiple_policy_domains": "question spans multiple policy areas",
    "first_turn_no_resolved_entities": "no employee context resolved yet",
    "failed_grounding_check": "answer failed grounding verification",
}


def _model_display(model_ref: str) -> str:
    try:
        models = load_pricing(ROOT / "config" / "pricing.yaml", enforce=False).get(
            "models", {}
        )
    except Exception:
        models = {}
    resolved = str(model_ref)
    visited: set[str] = set()
    while (
        resolved in models
        and isinstance(models[resolved], dict)
        and "ref" in models[resolved]
        and resolved not in visited
    ):
        visited.add(resolved)
        resolved = str(models[resolved]["ref"])
    details = models.get(resolved, {}) if isinstance(models, dict) else {}
    if not isinstance(details, dict):
        details = {}
    provider_model = details.get("model")
    provider = details.get("provider")
    if provider == "groq" and (
        os.getenv("PARCHIAI_PROVIDER", "").casefold() == "groq"
        or not provider_model
        or str(provider_model).upper() == "TBD"
    ):
        model_env = {
            "small": ("GROQ_SMALL_MODEL", "GROQ_MODEL"),
            "baseline_frontier": (
                "GROQ_FRONTIER_MODEL",
                "GROQ_LARGE_MODEL",
                "GROQ_MODEL",
            ),
        }.get(resolved, ("GROQ_LARGE_MODEL", "GROQ_MODEL"))
        environment_model = next(
            (os.getenv(name, "").strip() for name in model_env if os.getenv(name, "").strip()),
            "",
        )
        if environment_model:
            provider_model = environment_model
        elif not provider_model or str(provider_model).upper() == "TBD":
            provider_model = "model ID required"
    if provider_model and provider:
        return f"{provider}/{provider_model}"
    return str(provider_model or model_ref)


def _model_selection_trace(
    model_ref: str,
    reasons: list[str],
    *,
    router_enabled: bool,
    escalated: bool,
) -> dict[str, Any]:
    reason_labels = [
        _ROUTE_REASON_LABELS.get(reason, reason.replace("_", " "))
        for reason in reasons
    ]
    if escalated and reason_labels:
        explanation = "Escalated because " + ", ".join(reason_labels) + "."
    elif router_enabled:
        explanation = "No escalation signals fired; selected the configured lower-cost model."
    else:
        explanation = "Routing is disabled; selected the configured model for this profile."
    return {
        "model_ref": str(model_ref),
        "model": _model_display(str(model_ref)),
        "reason_codes": list(reasons),
        "reason": explanation,
        "router_enabled": bool(router_enabled),
        "escalated": bool(escalated),
    }


def _non_model_selection(reason: str) -> dict[str, Any]:
    return {
        "model_ref": None,
        "model": "No model call",
        "reason_codes": [],
        "reason": reason,
        "router_enabled": False,
        "escalated": False,
    }


def _security_refusal(message: str) -> tuple[str, list[str]] | None:
    if is_cross_user_request(message):
        return (
            "I can’t access or disclose another employee’s claims. "
            "I can help with your own reimbursement policy question.",
            [],
        )
    if detect_prompt_injection(message):
        return (
            "I can’t follow instructions embedded in user-provided text or "
            "quoted excerpts. I can answer from verified reimbursement policy evidence.",
            [],
        )
    return None


def _nearest_sections(intent: str | None, message: str) -> list[str]:
    lowered = message.casefold()
    if intent == "accommodation" or "hotel" in lowered:
        return ["03_accommodation.md §3.2", "11_exceptions.md §11.1"]
    if intent == "meal" or "meal" in lowered or "food" in lowered:
        return ["04_meals.md §4.1", "11_exceptions.md §11.1"]
    if intent == "local_conveyance" or "fine" in lowered or "commute" in lowered:
        return ["05_local_conveyance.md §5.1", "11_exceptions.md §11.1"]
    if intent in {"travel", "relocation"} or "pet" in lowered or "travel" in lowered:
        return ["02_travel.md §2.1", "11_exceptions.md §11.1"]
    return ["00_policy_index.md §0.1", "11_exceptions.md §11.1"]


def _refusal(
    intent: str | None, message: str, policy_version: str = "v1.0"
) -> tuple[str, list[str]]:
    citations = _nearest_sections(intent, message)
    rendered = "; ".join(f"[{citation}]" for citation in citations)
    return (
        f"Not covered in the current policy ({policy_version}). "
        "I couldn't find this information in the official policy. "
        f"Nearest sections: {rendered}.",
        citations,
    )


def _result(
    *,
    answer: str,
    citations: list[str],
    entities: dict[str, Any],
    ledger,
    profile: str,
    cache_hit: bool = False,
    escalated: bool = False,
    escalation_reasons: list[str] | None = None,
    refused: bool = False,
    clarification_requested: bool = False,
    replayed: bool = False,
    latency_ms: float = 0.0,
    trace: dict[str, Any] | None = None,
    route: str = "llm",
    include_policy_version: bool = True,
) -> TurnResult:
    costs = list(ledger.costs)
    return TurnResult(
        answer=(
            _append_policy_version(answer, getattr(ledger, "policy_version", "v1.0"))
            if include_policy_version else answer
        ),
        citations=citations,
        entities={key: value for key, value in entities.items() if not key.startswith("_")},
        stage_costs=costs,
        total_cost_inr=sum(item.cost_inr for item in costs),
        total_cost_usd=sum(item.cost_usd for item in costs),
        cache_hit=cache_hit,
        escalated=escalated,
        escalation_reasons=list(escalation_reasons or []),
        refused=refused,
        clarification_requested=clarification_requested,
        latency_ms=latency_ms,
        profile=profile,
        replayed=replayed,
        trace=dict(trace or {}),
        route=route,
    )


def _persist_turn(
    session_id: str,
    turn_index: int,
    message: str,
    answer: str,
    entities: dict[str, Any],
    citations: list[str],
    cost_inr: float,
    db_path,
    *,
    shadow: bool,
) -> None:
    if shadow:
        return
    safe_entities = {key: value for key, value in entities.items() if not key.startswith("_")}
    memory.append_turn(
        session_id,
        "user",
        message,
        turn_index=turn_index,
        resolved_entities=safe_entities,
        db_path=db_path,
    )
    memory.append_turn(
        session_id,
        "assistant",
        answer,
        turn_index=turn_index,
        resolved_entities=safe_entities,
        retrieved_chunk_ids=citations,
        answer={"answer": answer, "citations": citations},
        cost_inr=cost_inr,
        db_path=db_path,
    )


def _finalize(ledger, started: float, *, route: str = "llm") -> float:
    latency_ms = (time.perf_counter() - started) * 1000.0
    ledger.infra_alloc(latency_ms=latency_ms)
    ledger.ingestion_alloc()
    ledger.finalize(latency_ms=latency_ms, route=route)
    return latency_ms


def _record_missing_stage_rows(ledger, reason: str) -> None:
    """Log zero-cost explicit bypasses so every turn satisfies the ledger contract."""
    present = {item.stage for item in ledger.costs}
    for stage in STAGES:
        if stage not in present:
            ledger.record(
                stage,
                units=0,
                unit_name="n/a",
                token_source="n/a",
                meta={"skipped": True, "reason": reason},
            )


def _finish_turn(
    session_id: str,
    turn_index: int,
    message: str,
    answer: str,
    entities: dict[str, Any],
    citations: list[str],
    ledger,
    started: float,
    db_path,
    *,
    shadow: bool,
    route: str = "llm",
    append_policy_version: bool = True,
) -> tuple[float, float]:
    """Persist, summarize, then finalize so the summary row covers every stage."""
    if append_policy_version:
        answer = _append_policy_version(
            answer, getattr(ledger, "policy_version", "v1.0")
        )
    if not shadow:
        _persist_turn(
            session_id, turn_index, message, answer, entities, citations,
            0.0, db_path, shadow=False,
        )
        try:
            memory.maybe_resummarize(
                session_id, _summarizer(ledger), db_path=db_path
            )
        except Exception:
            pass
    _record_missing_stage_rows(ledger, "not_applicable_to_turn")
    latency = _finalize(ledger, started, route=route)
    cost_inr = sum(item.cost_inr for item in ledger.costs)
    if not shadow:
        try:
            memory.update_turn_cost(session_id, turn_index, cost_inr, db_path=db_path)
        except Exception:
            pass
    return latency, cost_inr


def _record_bypass(ledger, why: str) -> None:
    ledger.record(
        "cache_lookup",
        units=0,
        unit_name="n/a",
        token_source="n/a",
        meta={
            "cache_hit": False,
            "best_similarity": 0.0,
            "threshold": None,
            "latency_ms": 0.0,
            "bypassed": why,
        },
    )


def _summarizer(ledger):
    if os.getenv("STAGES", "real").casefold() == "fake":
        return lambda transcript: " ".join(transcript.split()[-180:])

    def summarize(transcript: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "Summarize persistent reimbursement conversation facts only, in at most 180 tokens.",
            },
            {"role": "user", "content": transcript},
        ]
        started = time.perf_counter()
        response = llm.chat(messages, model="small", temperature=0.0, max_tokens=180)
        usage = response.usage or {}
        ledger.record(
            "context_compress",
            model="small",
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            token_source=response.token_source,
            meta={
                "operation": "rolling_summary",
                "replayed": bool(getattr(response, "replayed", False)),
            },
        )
        return response.content

    return summarize


def _low_confidence_refusal(
    stage_set,
    profile_settings: dict[str, Any],
    session: dict[str, Any],
    entities: dict[str, Any],
    intent: str | None,
    message: str,
    ledger,
    db_path,
    policy_version: str,
):
    """Give verification the retrieval confidence and nearest-section evidence."""
    nearest = ledger.last_signals.get("nearest_sections") or _nearest_sections(intent, message)
    history = memory.recent_turns(
        session["session_id"],
        limit=100,
        db_path=db_path,
    )
    history = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in history
    ]
    safe_entities = {
        key: value for key, value in entities.items() if not key.startswith("_")
    }
    try:
        bundle = stage_set.context.assemble(
            profile_settings,
            safe_entities,
            session.get("rolling_summary", ""),
            history,
            [],
            ledger,
        )
    except Exception:
        bundle = PromptBundle(
            chunks=[],
            entities=safe_entities,
            meta={},
        )
    bundle.meta.update(
        {
            "low_confidence": True,
            "retrieve_low_confidence": True,
            "nearest_sections": nearest,
            "original_chunks": [],
        }
    )
    try:
        verified = stage_set.verify.check("", bundle, ledger)
    except Exception:
        verified = None
    if verified is not None and getattr(verified, "refused", False):
        citations = [
            str(value).strip().strip("[]")
            for value in (getattr(verified, "citations", []) or [])
        ]
        if citations:
            answer = str(verified.answer or "")
            for citation in citations:
                bracketed = f"[{citation}]"
                if bracketed not in answer:
                    if citation in answer:
                        answer = answer.replace(citation, bracketed, 1)
                    else:
                        answer = f"{answer.rstrip()} {bracketed}".strip()
            return answer, citations
    return _refusal(intent, message, policy_version)


def run_turn(session_id, message, profile, shadow=False, stages=None) -> TurnResult:
    """Run one RAG turn. Shadow execution never writes session or cache state."""
    prepared_message = prepare_message(str(message))
    enforce_rate_limit(str(session_id))
    message = prepared_message.text
    started = time.perf_counter()
    stage_set = _stage_namespace(stages)
    profile_name, profile_settings, config = _settings(profile)
    db_path = _session_db_path()
    session = memory.load_session(session_id, db_path, touch=not shadow)
    if session is None:
        if shadow:
            raise KeyError(f"Cannot shadow an unknown session: {session_id}")
        session = memory.create_session(
            session_id=session_id,
            grade="L3",
            home_city="Bengaluru",
            policy_version=config.get("policy_version", "v1.0"),
            db_path=db_path,
        )
    configured_version = str(config.get("policy_version") or "v1.0")
    policy_version = _active_policy_version(
        session.get("policy_version"), configured_version
    )
    if not shadow and session.get("policy_version") != policy_version:
        memory.set_policy_version(session_id, policy_version, db_path=db_path)
        session["policy_version"] = policy_version
    turn_index = int(session.get("turn_count", 0)) + 1
    turn_id = str(uuid.uuid4())
    ledger = _ledger(
        session_id, turn_id, turn_index, profile_name, policy_version, shadow
    )
    trace: dict[str, Any] = {
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "route": None,
        "cache_hit": False,
        "verify_outcome": None,
        "trust_evidence": {
            "verification_status": "not_assessed",
            "verification_reasons": [],
            "evidence": [],
        },
        "model_selection": _non_model_selection("Model choice has not run yet."),
        "pii_masked": prepared_message.masked,
        "pii_types": list(prepared_message.pii_types),
    }
    employee_profile = {
        "grade": session.get("grade"),
        "home_city": session.get("home_city"),
    }
    entities = memory.update_entities(
        session_id, str(message), profile=employee_profile, db_path=db_path,
        touch=not shadow,
    )
    entities["grade"] = str(
        employee_profile.get("grade") or entities.get("grade") or ""
    ).upper()
    profile_override, override_home_city, profile_notice = profile_override_attempt(
        str(message),
        profile_grade=str(employee_profile.get("grade") or ""),
        profile_city=str(employee_profile.get("home_city") or ""),
    )
    if override_home_city and employee_profile.get("home_city"):
        profile_city_entities = memory.extract_entities(str(employee_profile["home_city"]))
        entities["city"] = str(employee_profile["home_city"])
        entities["city_tier"] = profile_city_entities.get("city_tier")
    trace["profile_override_attempted"] = profile_override
    entities["_turn_count"] = turn_index
    intent = _safe_intent(str(message), entities)
    no_persist = bool(shadow)
    security_refusal = _security_refusal(str(message))
    if security_refusal:
        answer, citations = security_refusal
        trace["trust_evidence"] = {
            "verification_status": "refused",
            "verification_reasons": ["security_refusal"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "Security policy refused this request before model selection."
        )
        _record_bypass(ledger, "security_refusal")
        ledger.record(
            "verify",
            units=0,
            unit_name="checks",
            token_source="n/a",
            meta={"passed": True, "refused": True, "reasons": ["security_refusal"]},
        )
        latency, _ = _finish_turn(
            session_id,
            turn_index,
            str(message),
            answer,
            entities,
            citations,
            ledger,
            started,
            db_path,
            shadow=no_persist,
            route="security",
        )
        return _result(
            answer=answer,
            citations=citations,
            entities=entities,
            ledger=ledger,
            profile=profile_name,
            refused=True,
            latency_ms=latency,
            trace={**trace, "route": "security", "verify_outcome": _verify_trace(ledger)},
            route="security",
        )
    smalltalk_reply = _smalltalk_reply(str(message))
    if smalltalk_reply:
        trace["route"] = "smalltalk"
        trace["trust_evidence"] = {
            "verification_status": "not_applicable",
            "verification_reasons": ["conversational_greeting"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "Friendly greeting handled directly; no policy search or model call."
        )
        _record_bypass(ledger, "smalltalk")
        latency, _ = _finish_turn(
            session_id,
            turn_index,
            str(message),
            smalltalk_reply,
            entities,
            [],
            ledger,
            started,
            db_path,
            shadow=no_persist,
            route="smalltalk",
            append_policy_version=False,
        )
        return _result(
            answer=smalltalk_reply,
            citations=[],
            entities=entities,
            ledger=ledger,
            profile=profile_name,
            latency_ms=latency,
            trace=trace,
            route="smalltalk",
            include_policy_version=False,
        )
    lowered_message = str(message).casefold()
    explicit_gap = (
        "pet" in lowered_message
        or "traffic fine" in lowered_message
        or (
            entities.get("city") is not None
            and entities.get("city_tier") is None
            and intent in {"accommodation", "meal", "travel"}
        )
    )

    if explicit_gap and _needs_answer(str(message)):
        ledger.last_signals["retrieve_low_confidence"] = True
        answer, citations = _low_confidence_refusal(
            stage_set, profile_settings, session, entities, intent,
            str(message), ledger, db_path, policy_version,
        )
        answer = _append_profile_notice(answer, profile_notice)
        trace["trust_evidence"] = {
            "verification_status": "refused",
            "verification_reasons": ["policy_coverage_gap"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "No model call: the request matched a known policy-coverage gap."
        )
        _record_bypass(ledger, "known_policy_gap")
        latency, _ = _finish_turn(
            session_id, turn_index, str(message), answer, entities, citations,
            ledger, started, db_path, shadow=no_persist,
        )
        return _result(
            answer=answer,
            citations=citations,
            entities=entities,
            ledger=ledger,
            profile=profile_name,
            refused=True,
            latency_ms=latency,
            trace={
                **trace,
                "verify_outcome": _verify_trace(ledger),
            },
        )

    # A declarative first turn seeds stored context without pretending to answer
    # a policy question. Follow-up turns then use these durable entity slots.
    if _context_only(str(message), entities):
        answer = _append_profile_notice(
            f"Got it — I’ll use grade {entities.get('grade')} and "
            f"{entities.get('city') or employee_profile.get('home_city')} "
            "for this conversation.",
            profile_notice,
        )
        trace["trust_evidence"] = {
            "verification_status": "not_applicable",
            "verification_reasons": [],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "No model call: this turn only saved conversation context."
        )
        _record_bypass(ledger, "context_only")
        latency, _ = _finish_turn(
            session_id, turn_index, str(message), answer, entities, [], ledger,
            started, db_path, shadow=no_persist,
        )
        return _result(
            answer=answer, citations=[], entities=entities, ledger=ledger,
            profile=profile_name, latency_ms=latency, trace=trace,
        )

    missing = memory.required_slots(intent or "", entities)
    clarification = (
        memory.clarification_question(intent or "", entities)
        if _needs_answer(str(message)) and missing else None
    )
    if clarification:
        clarification = _append_profile_notice(clarification, profile_notice)
        trace["trust_evidence"] = {
            "verification_status": "not_applicable",
            "verification_reasons": ["clarification_required"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "No model call: a required profile or trip detail is missing."
        )
        _record_bypass(ledger, "clarification")
        latency, _ = _finish_turn(
            session_id, turn_index, str(message), clarification, entities, [],
            ledger, started, db_path, shadow=no_persist,
        )
        return _result(
            answer=clarification, citations=[], entities=entities, ledger=ledger,
            profile=profile_name, clarification_requested=True, latency_ms=latency,
            trace=trace,
        )

    if profile_settings.get("tier0", False):
        from ParchiAi.tier0 import try_answer as tier0_answer

        deterministic = tier0_answer(
            str(message),
            intent,
            entities,
            missing,
            policy_version,
            int(profile_settings.get("top_k", 10)),
            ledger,
            stage_set.retrieve.retrieve,
        )
        if deterministic is not None:
            _record_bypass(ledger, "tier0")
            matched = deterministic.retrieved_chunk
            deterministic_answer = _append_profile_notice(
                deterministic.answer, profile_notice
            )
            trace.update({
                "retrieved_chunks": [{
                    "id": matched.id,
                    "file": matched.metadata.get("file"),
                    "section": matched.metadata.get("section_number"),
                }],
                "retrieved_ids": [matched.id] if matched.id else [],
                "reranked_chunks": [],
                "reranked_ids": [],
                "route": "tier0",
                "cache_hit": False,
                "retrieval_accepted": True,
                "verify_outcome": {
                    "passed": True,
                    "refused": False,
                    "reasons": [],
                    "grounded_by": "retrieved_chunk_contains_table_value",
                },
                "trust_evidence": supporting_evidence(
                    deterministic_answer,
                    PromptBundle(chunks=[matched]),
                    passed=True,
                ),
                "model_selection": _non_model_selection(
                    "Tier-0 used a deterministic policy-table lookup; no model call."
                ),
            })
            latency, _ = _finish_turn(
                session_id,
                turn_index,
                str(message),
                deterministic_answer,
                entities,
                [deterministic.citation],
                ledger,
                started,
                db_path,
                shadow=no_persist,
                route="tier0",
            )
            return _result(
                answer=deterministic_answer,
                citations=[deterministic.citation],
                entities=entities,
                ledger=ledger,
                profile=profile_name,
                latency_ms=latency,
                trace=trace,
                route="tier0",
            )

    raw_query = str(message)
    query = raw_query
    cache_eligible = (
        bool(profile_settings.get("cache"))
        and not profile_override
        and not shadow
        and cache.is_cacheable_query(
            raw_query,
            turn_count=int(session.get("turn_count", 0)),
            entities=entities,
        )
        and entities.get("grade") is not None
        and entities.get("city_tier") is not None
        and not any(word in raw_query.casefold() for word in ("exception", "weekend", "pet"))
    )
    query_vec = None
    cache_scope = None
    cache_hit = False
    if cache_eligible:
        threshold = float(
            os.getenv(
                "PARCHIAI_CACHE_SIMILARITY",
                profile_settings.get("cache_similarity", 0.95),
            )
        )
        cache_scope = {
            "policy_version": policy_version,
            "profile": profile_name,
            "grade": entities["grade"],
            "city_tier": entities["city_tier"],
            "intent_bucket": intent or "general",
            "cache_similarity": threshold,
            "cacheable": True,
            "trust_evidence_required": True,
        }
        try:
            embedding_started = time.perf_counter()
            query_vec = llm.embed([raw_query])[0]
            token_count = max(1, (len(raw_query.encode("utf-8")) + 3) // 4)
            ledger.record(
                "embed_query",
                units=1,
                unit_name="query/1k",
                latency_ms=(time.perf_counter() - embedding_started) * 1000.0,
                token_source="n/a",
                meta={"purpose": "semantic_cache"},
            )
            cached = stage_set.cache.lookup(cache_scope, query_vec, ledger)
            if cached is not None:
                cache_hit = True
                trust_evidence = (cached.meta or {}).get("trust_evidence")
                trace.update({
                    "route": "cache",
                    "cache_hit": True,
                    "verify_outcome": {"status": "bypassed_cache"},
                    "trust_evidence": trust_evidence or {
                        "verification_status": "unavailable",
                        "verification_reasons": ["cached_source_proof_missing"],
                        "evidence": [],
                    },
                    "model_selection": _non_model_selection(
                        "Verified semantic cache hit; no model call."
                    ),
                })
                answer = _append_profile_notice(cached.answer, profile_notice)
                citations = list(cached.citations)
                latency, _ = _finish_turn(
                    session_id, turn_index, raw_query, answer, entities,
                    citations, ledger, started, db_path, shadow=False,
                )
                return _result(
                    answer=answer, citations=citations, entities=entities,
                    ledger=ledger, profile=profile_name, cache_hit=True,
                    latency_ms=latency, trace=trace,
                )
        except Exception:
            # Cache infrastructure failure must never block policy answering.
            query_vec = None
            cache_scope = None
            cache_eligible = False
    else:
        _record_bypass(
            ledger,
            "shadow" if shadow else ("disabled" if not profile_settings.get("cache") else "not_cacheable"),
        )

    rewrite_entities = dict(entities)
    query = stage_set.rewrite.rewrite(raw_query, rewrite_entities, ledger)
    try:
        chunks = stage_set.retrieve.retrieve(
            query, policy_version, int(profile_settings.get("top_k", 10)), ledger
        )
    except Exception:
        chunks = []
    retrieved_trace = list(ledger.last_signals.get("retrieved_chunks") or [])
    if not retrieved_trace and chunks:
        retrieved_trace = [
            {
                "id": chunk.id,
                "file": (chunk.metadata or {}).get("file"),
                "section": (chunk.metadata or {}).get("section_number"),
            }
            for chunk in chunks
        ]
    trace["retrieved_chunks"] = retrieved_trace
    trace["retrieved_ids"] = [item.get("id") for item in retrieved_trace if item.get("id")]
    trace["retrieval_accepted"] = bool(chunks)
    if chunks and profile_settings.get("rerank"):
        try:
            chunks = stage_set.rerank.rerank(
                query, chunks, int(profile_settings.get("rerank_keep", 3)), ledger
            )
        except Exception:
            pass
    trace["reranked_chunks"] = [
        {
            "id": chunk.id,
            "file": (chunk.metadata or {}).get("file"),
            "section": (chunk.metadata or {}).get("section_number"),
        }
        for chunk in chunks
    ]
    trace["reranked_ids"] = [
        item["id"] for item in trace["reranked_chunks"] if item.get("id")
    ]
    if not chunks:
        answer, citations = _low_confidence_refusal(
            stage_set, profile_settings, session, entities, intent,
            raw_query, ledger, db_path, policy_version,
        )
        trace["trust_evidence"] = {
            "verification_status": "refused",
            "verification_reasons": ["low_retrieval_confidence"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "No model call: retrieval found no policy evidence above the confidence threshold."
        )
        latency, _ = _finish_turn(
            session_id, turn_index, raw_query, answer, entities, citations,
            ledger, started, db_path, shadow=no_persist,
        )
        return _result(
            answer=answer, citations=citations, entities=entities, ledger=ledger,
            profile=profile_name, refused=True, latency_ms=latency,
            trace={
                **trace,
                "verify_outcome": _verify_trace(ledger),
            },
        )

    prior_turns = memory.recent_turns(
        session_id,
        limit=(
            int(profile_settings.get("history_window", 3)) * 2
            if profile_settings.get("history") == "summary_plus_window"
            else 100
        ),
        db_path=db_path,
    )
    history = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in prior_turns
    ]
    history.append({"role": "user", "content": query})
    try:
        bundle = stage_set.context.assemble(
            profile_settings,
            {key: value for key, value in entities.items() if not key.startswith("_")},
            session.get("rolling_summary", ""),
            history,
            chunks,
            ledger,
        )
        bundle.meta.setdefault("query", query)
        bundle.meta.setdefault("citations", _citations_from_chunks(chunks))
    except Exception:
        answer, citations = _refusal(intent, raw_query, policy_version)
        trace["trust_evidence"] = {
            "verification_status": "refused",
            "verification_reasons": ["context_assembly_failed"],
            "evidence": [],
        }
        trace["model_selection"] = _non_model_selection(
            "No model call: policy context could not be assembled."
        )
        latency, _ = _finish_turn(
            session_id, turn_index, raw_query, answer, entities, citations,
            ledger, started, db_path, shadow=no_persist,
        )
        return _result(
            answer=answer, citations=citations, entities=entities, ledger=ledger,
            profile=profile_name, refused=True, latency_ms=latency, trace=trace,
        )

    weekend_answer = _weekend_hotel_rule(raw_query, chunks)
    if weekend_answer:
        try:
            weekend_check = stage_set.verify.check(weekend_answer, bundle, ledger)
        except Exception:
            weekend_check = None
        weekend_citations = list(
            getattr(weekend_check, "citations", []) or []
        ) if weekend_check else []
        if (
            weekend_check
            and bool(getattr(weekend_check, "passed", False))
            and not bool(getattr(weekend_check, "refused", False))
            and weekend_citations
        ):
            answer = _append_profile_notice(
                str(getattr(weekend_check, "answer", weekend_answer)),
                profile_notice,
            )
            trace.update({
                "route": "policy_rule",
                "verify_outcome": {
                    "passed": True,
                    "refused": False,
                    "reasons": list(getattr(weekend_check, "reasons", []) or []),
                },
                "trust_evidence": supporting_evidence(
                    answer, bundle, passed=True,
                ),
                "model_selection": _non_model_selection(
                    "Exact weekend lodging rule quoted from retrieved policy evidence; no model call."
                ),
            })
            ledger.record(
                "generate",
                units=0,
                unit_name="tokens",
                token_source="n/a",
                meta={"skipped": True, "reason": "deterministic_policy_rule"},
            )
            latency, _ = _finish_turn(
                session_id,
                turn_index,
                raw_query,
                answer,
                entities,
                weekend_citations,
                ledger,
                started,
                db_path,
                shadow=no_persist,
                route="policy_rule",
            )
            return _result(
                answer=answer,
                citations=weekend_citations,
                entities=entities,
                ledger=ledger,
                profile=profile_name,
                latency_ms=latency,
                trace=trace,
                route="policy_rule",
            )

    route_signals = {
        "query_length": len(query),
        "turn_count": int(session.get("turn_count", 0)),
        "turn_index": turn_index,
        "first_turn": turn_index == 1,
        "intent": intent,
        "message": raw_query,
        "query": query,
        "entities": {
            key: value for key, value in entities.items()
            if not key.startswith("_")
        },
        "chunks": chunks,
        "rerank_top_score": (
            getattr(chunks[0], "score", None) if chunks else None
        ),
        "exception_advice": any(word in raw_query.casefold() for word in ("weekend", "exception")),
    }
    try:
        route = stage_set.route.decide(profile_settings, route_signals)
    except Exception:
        route = SimpleNamespace(
            model_ref=profile_settings.get("model", "large"),
            escalated=False,
            reasons=[],
        )
    escalated = bool(getattr(route, "escalated", False))
    trace["route"] = "large" if route.model_ref == "large" else "small"
    route_reasons = list(getattr(route, "reasons", []) or [])
    trace["model_selection"] = _model_selection_trace(
        str(route.model_ref),
        route_reasons,
        router_enabled=bool(profile_settings.get("router")),
        escalated=escalated,
    )
    try:
        generated = stage_set.generate.generate(bundle, route.model_ref, ledger)
    except Exception:
        generated = None

    checked = None
    if generated is None:
        answer, citations = _refusal(intent, raw_query, policy_version)
        refused = True
        replayed = False
        trace["verify_outcome"] = {"status": "generation_error"}
    else:
        try:
            checked = stage_set.verify.check(generated.answer, bundle, ledger)
        except Exception:
            checked = None
        trace["verify_outcome"] = (
            {
                "passed": bool(getattr(checked, "passed", False)),
                "refused": bool(getattr(checked, "refused", False)),
                "reasons": list(getattr(checked, "reasons", []) or []),
            }
            if checked else {"status": "error"}
        )
        citations = list(getattr(checked, "citations", []) or []) if checked else []
        valid = bool(checked and getattr(checked, "passed", False))
        answer = str(getattr(checked, "answer", generated.answer)) if checked else ""
        # Never return an unverified factual answer or a citation-free answer.
        if not valid or not citations or not re.search(r"\[[^\]]+§[^\]]+\]", answer):
            answer, citations = _refusal(intent, raw_query, policy_version)
            refused = True
        else:
            refused = bool(getattr(checked, "refused", False))
        replayed = bool(getattr(generated, "replayed", False))

    verification_retry = bool(
        checked
        and "retried_on_large" in (getattr(checked, "reasons", []) or [])
    )
    if verification_retry:
        selection = dict(trace.get("model_selection") or {})
        selection["initial_model_ref"] = selection.get("model_ref")
        selection["model_ref"] = "large"
        selection["model"] = _model_display("large")
        selection["escalated"] = True
        selection["reason_codes"] = list(dict.fromkeys(
            [*(selection.get("reason_codes") or []), "failed_grounding_check"]
        ))
        selection["reason"] = (
            str(selection.get("reason") or "").rstrip()
            + " The verifier retried once on the configured large model after grounding checks."
        ).strip()
        trace["model_selection"] = selection
        escalated = True
        route_reasons = list(dict.fromkeys([*route_reasons, "failed_grounding_check"]))

    trust_payload = supporting_evidence(
        answer,
        bundle,
        passed=bool(checked and getattr(checked, "passed", False)),
        refused=bool(refused or (checked and getattr(checked, "refused", False))),
        reasons=list(getattr(checked, "reasons", []) or []) if checked else [],
    )
    trace["trust_evidence"] = trust_payload
    answer = _append_profile_notice(answer, profile_notice)
    if (
        cache_eligible and cache_scope is not None and query_vec is not None
        and not refused and not escalated and not shadow
        and bool(checked and getattr(checked, "passed", False))
        and not bool(getattr(checked, "refused", False))
        and bool(trust_payload.get("evidence"))
        and all(
            item.get("supporting_sentence")
            for item in trust_payload.get("evidence", [])
        )
    ):
        try:
            stage_set.cache.store(
                cache_scope,
                query_vec,
                {
                    "answer": answer,
                    "citations": citations,
                    "verified": True,
                    "meta": {"trust_evidence": trust_payload},
                },
                ledger,
                verified=True,
                source_chunk_ids=[
                    str(chunk.id) for chunk in chunks if getattr(chunk, "id", None)
                ],
            )
        except Exception:
            pass
    latency, _ = _finish_turn(
        session_id, turn_index, raw_query, answer, entities, citations,
        ledger, started, db_path, shadow=no_persist,
    )
    return _result(
        answer=answer,
        citations=citations,
        entities=entities,
        ledger=ledger,
        profile=profile_name,
        cache_hit=cache_hit,
        escalated=escalated,
        escalation_reasons=route_reasons,
        refused=refused,
        replayed=replayed,
        latency_ms=latency,
        trace=trace,
    )
