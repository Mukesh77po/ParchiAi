"""OWNER: A — one-turn policy CLI using the real retrieval and answer stages."""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from ParchiAi.config import (
    PLACEHOLDER_NOTICE,
    ROOT,
    load_pricing,
    load_settings,
    resolve_profile,
)
from ParchiAi.types import GenResult, STAGES, fmt_money


def _disable_values(values: list[str] | None) -> list[str]:
    parsed: list[str] = []
    for value in values or []:
        parsed.extend(part.strip() for part in value.split(",") if part.strip())
    env_value = os.getenv("PARCHIAI_DISABLE", os.getenv("DISABLE", ""))
    parsed.extend(part.strip() for part in env_value.split(",") if part.strip())
    return list(dict.fromkeys(parsed))


def _print_stage_costs(ledger, placeholder: bool) -> None:
    print("\nPer-stage cost")
    print(f"{'stage':<20} {'input':>8} {'output':>8} {'cost':>24} {'latency_ms':>12}")
    for stage in STAGES:
        costs = [item for item in ledger.costs if item.stage == stage]
        if not costs:
            continue
        for cost in costs:
            display = "TBD" if placeholder else fmt_money(cost.cost_inr, cost.cost_usd)
            print(
                f"{cost.stage:<20} {cost.input_tokens:>8} {cost.output_tokens:>8} "
                f"{display:>24} {cost.latency_ms:>12.1f}"
            )
    total = ledger.totals()
    total_display = "TBD" if placeholder else fmt_money(total["cost_inr"], total["cost_usd"])
    print(f"{'TOTAL (non-shadow)':<20} {'':>8} {'':>8} {total_display:>24}")
    if placeholder:
        print(PLACEHOLDER_NOTICE)


def _prefix_cache_line(usage: dict[str, Any], model_ref: str) -> str:
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens", details.get("cache_read_input_tokens", 0)) or 0)
    if cached <= 0:
        return "Prefix-cache saving: not reported by provider"
    pricing = load_pricing(enforce=False)
    model = pricing.get("models", {}).get(model_ref, {})
    full_rate = model.get("input_per_1m_tokens_usd") if isinstance(model, dict) else None
    cached_rate = model.get("cached_input_per_1m_tokens_usd") if isinstance(model, dict) else None
    fx = pricing.get("usd_to_inr")
    if all(isinstance(value, (int, float)) for value in (full_rate, cached_rate, fx)):
        saved_usd = cached * (float(full_rate) - float(cached_rate)) / 1_000_000
        return f"Prefix-cache saving: {cached} cached input tokens; {fmt_money(saved_usd * float(fx), saved_usd)}"
    return f"Prefix-cache saving: {cached} cached input tokens; monetary saving TBD"


def run_question(
    message: str,
    *,
    profile: str = "optimized",
    grade: str = "L2",
    city: str = "Bengaluru",
    session_id: str | None = None,
    disables: list[str] | None = None,
    fake: bool = False,
    persist_dir: str | Path = ROOT / "out" / "chroma",
    db_path: str | Path | None = None,
    ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    pricing = load_pricing(enforce=True)
    settings = load_settings()
    policy_version = str(settings.get("policy_version", "v1.0"))
    profile_config = resolve_profile(profile, disable=disables, settings=settings)
    stages_setting = os.getenv("STAGES", "real").casefold()
    use_fake = fake or stages_setting == "fake"

    from ParchiAi import context, generate, memory, rerank, retrieve, route, verify
    from ParchiAi.ledger import TurnLedger
    from ParchiAi.llm import FakeLLM
    from ParchiAi.ingest import ingest

    if db_path is None:
        db_path = ROOT / "out" / "sessions.sqlite"
    session_id = session_id or str(uuid.uuid4())
    session = memory.load_session(session_id, db_path)
    if session is None:
        session = memory.create_session(
            session_id=session_id,
            grade=grade,
            home_city=city,
            policy_version=policy_version,
            db_path=db_path,
        )
    profile_entities = {"grade": grade.upper(), "home_city": city}
    entities = memory.update_entities(session_id, message, profile_entities, db_path)
    turn_index = int(session.get("turn_count", 0)) + 1
    ledger = TurnLedger(
        session_id=session_id,
        turn_id=str(uuid.uuid4()),
        turn_index=turn_index,
        profile=profile,
        policy_version=policy_version,
        db_path=ledger_path or ROOT / "out" / "ledger.sqlite",
        pricing=pricing,
    )

    # The A-owned CLI is intentionally bypassing B's cache/rewrite stages for
    # this direct stage-check command; it emits zero-cost rows for no-op stages.
    ledger.record(
        "cache_lookup", units=0, unit_name="queries", token_source="n/a",
        meta={"enabled": False, "entrypoint": "ask"},
    )
    ledger.record(
        "rewrite", units=0, unit_name="rewrites", token_source="n/a",
        meta={"enabled": False, "reason": "query is already self-contained"},
    )

    index_path = Path(persist_dir)
    try:
        retrieve.configure_retriever(index_path)
        chunks = retrieve.retrieve(message, policy_version, int(profile_config["top_k"]), ledger)
    except FileNotFoundError:
        policies_dir = ROOT / "data" / "policies" / policy_version
        ingest(policies_dir, persist_dir=index_path, policy_version=policy_version)
        retrieve.configure_retriever(index_path)
        chunks = retrieve.retrieve(message, policy_version, int(profile_config["top_k"]), ledger)
    best_retrieval_score = max((float(chunk.score or 0) for chunk in chunks), default=0.0)
    if best_retrieval_score < 0.45 and ledger.last_signals.get("missing_specific_terms"):
        # A high lexical coincidence on generic words must not turn a missing
        # subject (for example an unlisted city or uncovered item) into policy.
        ledger.last_signals["retrieve_low_confidence"] = True
        if chunks:
            ledger.last_signals["nearest_sections"] = [
                {
                    "file": chunk.metadata.get("file"),
                    "doc_id": chunk.metadata.get("doc_id"),
                    "section_number": chunk.metadata.get("section_number"),
                    "score": chunk.score,
                }
                for chunk in chunks[:3]
            ]

    rerank.configure_reranker(enabled=bool(profile_config.get("rerank", False)))
    keep = int(profile_config.get("rerank_keep", len(chunks))) if profile_config.get("rerank") else False
    ranked = rerank.rerank(message, chunks, keep, ledger)
    summary = str(session.get("rolling_summary") or "")
    window = max(int(profile_config.get("history_window", 3)) * 2, 2)
    history = memory.recent_turns(session_id, limit=10000 if profile_config.get("history") == "full" else window,
                                  db_path=db_path)
    bundle = context.assemble(profile_config, entities, summary, history, ranked, ledger)
    bundle.meta["profile_config"] = profile_config
    bundle.meta["profile"] = profile
    bundle.meta["low_confidence"] = bool(ledger.last_signals.get("retrieve_low_confidence"))
    bundle.messages.append({"role": "user", "content": message})

    top_score = max((float(chunk.score or 0) for chunk in ranked), default=None)
    decision = route.decide(
        profile_config,
        {
            "message": message,
            "entities": entities,
            "chunks": ranked,
            "rerank_top_score": top_score,
            "turn_index": turn_index,
            "first_turn": turn_index == 1,
        },
    )
    bundle.meta["route_escalated"] = decision.escalated
    generate.configure_generator(FakeLLM() if use_fake else None)
    if bundle.meta.get("low_confidence"):
        ledger.record(
            "generate",
            model=decision.model_ref,
            units=0,
            unit_name="tokens",
            token_source="n/a",
            meta={"skipped": True, "reason": "low_retrieval_confidence"},
        )
        verified = verify.check("", bundle, ledger)
        generated = GenResult(answer=verified.answer, usage={}, model=decision.model_ref)
    else:
        generated = generate.generate(bundle, decision.model_ref, ledger)
        verified = verify.check(generated.answer, bundle, ledger)

    ledger.infra_alloc()
    ledger.ingestion_alloc()
    ledger.finalize()
    memory.append_turn(
        session_id,
        "user",
        message,
        turn_index=turn_index,
        resolved_entities=entities,
        db_path=db_path,
    )
    answer_payload = {
        "answer": verified.answer,
        "citations": verified.citations,
        "refused": verified.refused,
        "profile": profile,
    }
    memory.append_turn(
        session_id,
        "assistant",
        verified.answer,
        turn_index=turn_index,
        resolved_entities=entities,
        retrieved_chunk_ids=[chunk.id for chunk in ranked if chunk.id],
        answer=answer_payload,
        cost_inr=None if pricing.get("_placeholder_pricing") else ledger.totals()["cost_inr"],
        db_path=db_path,
    )

    generate_costs = [cost for cost in ledger.costs if cost.stage == "generate"]
    result = {
        "answer": verified.answer,
        "citations": verified.citations,
        "entities": entities,
        "profile": profile,
        "model": decision.model_ref,
        "escalated": (decision.escalated and not verified.refused) or "retried_on_large" in verified.reasons,
        "escalation_reasons": decision.reasons + verified.reasons,
        "refused": verified.refused,
        "stage_costs": ledger.costs,
        "input_tokens": sum(cost.input_tokens for cost in generate_costs),
        "costs_reportable": not bool(pricing.get("_placeholder_pricing")),
        "replayed": generated.replayed,
        "usage": generated.usage,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="employee reimbursement question")
    parser.add_argument("--profile", choices=("baseline", "optimized", "baseline_mid", "baseline_frontier"),
                        default=os.getenv("PROFILE", "optimized"))
    parser.add_argument("--grade", choices=("L1", "L2", "L3", "L4"), default="L2")
    parser.add_argument("--city", default="Bengaluru")
    parser.add_argument("--session-id")
    parser.add_argument("--disable", action="append", metavar="cache|rerank|router|compression|history",
                        help="disable an optimization; repeat or pass comma-separated names")
    parser.add_argument("--fake", action="store_true", help="use deterministic FakeLLM for local checks")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "out" / "chroma")
    parser.add_argument("--sessions-db", type=Path, default=ROOT / "out" / "sessions.sqlite")
    parser.add_argument("--ledger-db", type=Path, default=ROOT / "out" / "ledger.sqlite")
    args = parser.parse_args(argv)
    try:
        result = run_question(
            args.question,
            profile=args.profile,
            grade=args.grade,
            city=args.city,
            session_id=args.session_id,
            disables=_disable_values(args.disable),
            fake=args.fake,
            persist_dir=args.index_dir,
            db_path=args.sessions_db,
            ledger_path=args.ledger_db,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print(result["answer"])
    print(f"Profile: {result['profile']} | Model: {result['model']}"
          f" | Escalated: {result['escalated']}")
    if result["escalation_reasons"]:
        print("Routing/verification signals: " + ", ".join(result["escalation_reasons"]))
    if result["replayed"]:
        print("LLM response: replayed")
    print(_prefix_cache_line(result["usage"], result["model"]))
    _print_stage_costs(
        _LedgerView(result["stage_costs"]),
        placeholder=not result["costs_reportable"],
    )
    print(f"Generate input tokens: {result['input_tokens']}")
    return 0


class _LedgerView:
    """Minimal read-only view for consistent CLI table rendering."""
    def __init__(self, costs):
        self.costs = costs

    def totals(self):
        stage_costs = [item for item in self.costs if item.stage != "turn_summary"]
        return {
            "cost_usd": sum(item.cost_usd for item in stage_costs),
            "cost_inr": sum(item.cost_inr for item in stage_costs),
        }


if __name__ == "__main__":
    raise SystemExit(main())
