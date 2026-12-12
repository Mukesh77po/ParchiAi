import json
import os
from pathlib import Path

import pytest

from ParchiAi.config import load_settings, resolve_profile
from ParchiAi.types import Chunk, PromptBundle, StageCost, STAGES


class RecordingLedger:
    def __init__(self):
        self.costs = []
        self.last_signals = {}

    def record(self, stage, **kwargs):
        cost = StageCost(
            stage=stage,
            model=kwargs.get("model"),
            input_tokens=kwargs.get("input_tokens", 0),
            output_tokens=kwargs.get("output_tokens", 0),
            units=kwargs.get("units", 0),
            unit_name=kwargs.get("unit_name", "n/a"),
            cost_usd=0,
            cost_inr=0,
            latency_ms=kwargs.get("latency_ms", 0),
            token_source=kwargs.get("token_source", "n/a"),
            cache_hit=kwargs.get("cache_hit", False),
            escalated=kwargs.get("escalated", False),
            meta=kwargs.get("meta", {}),
        )
        self.costs.append(cost)
        return cost


def test_profile_fidelity_and_ablation_resolution(monkeypatch):
    monkeypatch.delenv("DISABLE", raising=False)
    monkeypatch.delenv("PARCHIAI_DISABLE", raising=False)
    settings = load_settings()
    baseline = resolve_profile("baseline", settings=settings)
    optimized = resolve_profile("optimized", settings=settings)
    allowed_differences = {
        "model", "escalation_model", "rerank", "rerank_keep", "cache",
        "cache_similarity", "cache_single_turn_only", "history", "history_window",
        "summary_tokens", "compression", "compression_tokens", "router", "max_output",
        "tier0",
    }
    ignored = {"_profile_name", "_disabled"}
    differences = {
        key for key in set(baseline) | set(optimized)
        if key not in ignored and baseline.get(key) != optimized.get(key)
    }
    assert differences <= allowed_differences
    assert baseline["model"] == "large" and baseline["rerank"] is False
    assert baseline["cache"] is False and baseline["history"] == "full"
    assert optimized["model"] == "small" and optimized["rerank"] is True

    assert resolve_profile("optimized", disable=["cache"])["cache"] is False
    assert resolve_profile("optimized", disable=["rerank"])["rerank"] is False
    assert resolve_profile("optimized", disable=["compression"])["compression"] is False
    assert resolve_profile("optimized", disable=["history"])["history"] == "full"
    monkeypatch.setenv("DISABLE", "router")
    assert resolve_profile("optimized")["router"] is False


def test_context_order_window_dedup_and_compression_metrics():
    from ParchiAi.context import SYSTEM_INSTRUCTION, assemble

    text = (
        "The L3 hotel limit is ₹7,000 per eligible night. "
        "Manager approval is required before booking."
    )
    first = Chunk(
        text=text,
        metadata={"doc_id": "hotel", "file": "03_accommodation.md", "section_number": "3.2"},
        score=0.9,
        id="first",
    )
    duplicate = Chunk(
        text=text + " This.",
        metadata={"doc_id": "hotel-copy", "file": "03_accommodation.md", "section_number": "3.2"},
        score=0.7,
        id="duplicate",
    )
    history = [
        {"role": role, "content": f"turn-{turn}-{role}", "turn_index": turn}
        for turn in range(1, 6)
        for role in ("user", "assistant")
    ]
    ledger = RecordingLedger()
    bundle = assemble(
        "optimized",
        {"grade": "L3", "city": "Mumbai"},
        "The employee is asking about a hotel cap.",
        history,
        [first, duplicate],
        ledger,
    )
    assert bundle.system.startswith(SYSTEM_INSTRUCTION)
    assert bundle.system.index("Employee context") < bundle.system.index("Rolling summary")
    assert bundle.system.index("Rolling summary") < bundle.system.index("Recent conversation")
    assert bundle.system.index("Recent conversation") < bundle.system.index("[03_accommodation.md §3.2]")
    assert "turn-1-user" not in bundle.system
    assert "turn-3-user" in bundle.system
    assert len(bundle.chunks) == 1
    assert bundle.meta["chunks_in"] == 2
    assert bundle.meta["chunks_used"] == 1
    assert bundle.meta["dropped_for_duplication"] == 1
    assert bundle.meta["context_tokens"] <= bundle.meta["context_max_tokens"]
    assert ledger.costs[-1].stage == "context_compress"
    assert ledger.costs[-1].meta["chunks_used"] == 1


def test_baseline_context_keeps_all_chunks_and_full_history():
    from ParchiAi.context import assemble

    chunks = [
        Chunk(text=f"Source sentence number {index}.", metadata={
            "file": f"doc{index}.md", "section_number": "1.1",
        })
        for index in range(5)
    ]
    history = [{"role": "user", "content": f"old-{i}", "turn_index": i} for i in range(1, 8)]
    bundle = assemble("baseline", {}, "", history, chunks, RecordingLedger())
    assert len(bundle.chunks) == 5
    assert "old-1" in bundle.system and "old-7" in bundle.system
    assert bundle.meta["compression_enabled"] is False
    assert bundle.meta["chunks_used"] == 5


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        ({"rerank_top_score": 0.44, "entities": {"grade": "L3"}}, "rerank_top_score_below_0.45"),
        ({"conflicting_numbers": True, "entities": {"grade": "L3"}}, "conflicting_numbers_across_chunks"),
        ({"message": "Is it allowed if I need an exception?", "entities": {"grade": "L3"}}, "exception_or_override_intent"),
        ({"message": "hotel and meal reimbursement", "entities": {"grade": "L3"}}, "multiple_policy_domains"),
        ({"first_turn": True, "turn_index": 1, "entities": {}}, "first_turn_no_resolved_entities"),
        ({"grounding_failed": True, "entities": {"grade": "L3"}}, "failed_grounding_check"),
    ],
)
def test_optimized_router_escalates_on_each_explicit_signal(signals, expected):
    from ParchiAi.route import decide

    decision = decide("optimized", signals)
    assert decision.model_ref == "large"
    assert decision.escalated is True
    assert expected in decision.reasons


def test_router_defaults_small_and_no_router_ablation_forces_large():
    from ParchiAi.route import decide

    ordinary = decide("optimized", {"entities": {"grade": "L3"}, "first_turn": False})
    assert ordinary.model_ref == "small"
    forced = decide(resolve_profile("optimized", disable=["router"]), {
        "entities": {"grade": "L3"},
        "first_turn": False,
    })
    assert forced.model_ref == "large"
    baseline = decide("baseline", {"message": "hotel", "entities": {"grade": "L3"}})
    assert baseline.model_ref == "large"
    assert baseline.escalated is False


def test_verify_allows_cited_grounded_arithmetic():
    from ParchiAi.verify import check

    chunk = Chunk(
        text="An L3 hotel cap is ₹7,000 per night.",
        metadata={"file": "03_accommodation.md", "section_number": "3.2"},
    )
    bundle = PromptBundle(
        chunks=[chunk],
        entities={"grade": "L3", "nights": 3},
        meta={"grounding_context": "grade=L3; nights=3\nAn L3 hotel cap is ₹7,000 per night."},
    )
    answer = "3 nights × ₹7,000 = ₹21,000 [03_accommodation.md §3.2]."
    result = check(answer, bundle, RecordingLedger())
    assert result.passed is True
    assert result.refused is False


def test_verify_retries_large_then_falls_back_to_verbatim_excerpt(tmp_path, monkeypatch):
    from ParchiAi.generate import configure_generator
    from ParchiAi.llm import ChatResponse
    from ParchiAi.verify import check
    from ParchiAi.ledger import TurnLedger

    class SequenceLLM:
        def __init__(self, answers):
            self.answers = iter(answers)
            self.models = []

        def chat(self, messages, model=None, **kwargs):
            self.models.append(model)
            answer = next(self.answers)
            return ChatResponse(
                content=answer,
                usage={"prompt_tokens": 40, "completion_tokens": 10},
                model=str(model),
                token_source="provider",
            )

    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    pricing = {
        "usd_to_inr": 80,
        "models": {
            "small": {"input_per_1m_tokens_usd": 1, "output_per_1m_tokens_usd": 2},
            "large": {"input_per_1m_tokens_usd": 3, "output_per_1m_tokens_usd": 6},
        },
        "embeddings": {"local_compute_usd_per_1k_queries": 0},
        "reranker": {"local_compute_usd_per_1k_queries": 0},
        "infra": {"host_hourly_usd": 1, "measured_queries_per_hour": 1,
                  "ingestion_usd_total": 0, "assumed_corpus_queries_lifetime": 1},
    }
    ledger = TurnLedger("verify-retry", "turn", pricing=pricing,
                        db_path=tmp_path / "ledger.sqlite")
    chunk = Chunk(
        text="The approved hotel cap is ₹7,000 per night.",
        metadata={"file": "03_accommodation.md", "section_number": "3.2"},
    )
    bundle = PromptBundle(
        system="Answer from evidence.",
        messages=[{"role": "system", "content": "Answer from evidence."},
                  {"role": "user", "content": "What is the hotel cap?"}],
        chunks=[chunk],
        entities={"grade": "L3"},
        meta={
            "profile": "optimized",
            "profile_config": resolve_profile("optimized"),
            "grounding_context": chunk.text,
            "original_chunks": [chunk],
        },
    )
    invalid = "The cap is ₹9,000 per night [03_accommodation.md §3.2]."
    valid = "The approved hotel cap is ₹7,000 per night [03_accommodation.md §3.2]."
    sequence = SequenceLLM([valid])
    configure_generator(sequence)
    try:
        result = check(invalid, bundle, ledger)
    finally:
        configure_generator(None)
    assert result.passed is True
    assert result.answer == valid
    assert sequence.models == ["large"]
    assert any(cost.stage == "generate" for cost in ledger.costs)

    sequence = SequenceLLM([invalid])
    configure_generator(sequence)
    try:
        failed = check(invalid, bundle, ledger)
    finally:
        configure_generator(None)
    assert failed.passed is False
    assert "The approved hotel cap is ₹7,000 per night." in failed.answer
    assert "Please confirm with HR." in failed.answer


def test_verify_low_confidence_refuses_and_lists_nearest_sections():
    from ParchiAi.verify import check

    bundle = PromptBundle(
        meta={
            "low_confidence": True,
            "nearest_sections": [
                {"file": "05_local_conveyance.md", "section_number": "5.1"},
            ],
        },
    )
    result = check("anything", bundle, RecordingLedger())
    assert result.refused is True
    assert result.answer.startswith("Not covered in the current policy (v1.0).")
    assert "[05_local_conveyance.md §5.1]" in result.answer


def test_cli_profiles_and_no_rerank_change_generate_tokens(tmp_path, monkeypatch):
    from ParchiAi.ask import run_question
    from ParchiAi.ingest import ingest

    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    index = tmp_path / "chroma"
    ingest(
        Path("tests/fixtures/mini_policies"),
        persist_dir=index,
        policy_version="v1.0",
    )
    common = {
        "message": "What is the Tier-1 hotel cap per night for an L3 employee?",
        "grade": "L3",
        "city": "Mumbai",
        "fake": True,
        "persist_dir": index,
        "db_path": tmp_path / "sessions.sqlite",
        "ledger_path": tmp_path / "ledger.sqlite",
    }
    optimized = run_question(session_id="opt", profile="optimized", **common)
    baseline = run_question(session_id="base", profile="baseline", **common)
    no_rerank = run_question(session_id="no-rerank", profile="optimized",
                             disables=["rerank"], **common)
    no_router = run_question(session_id="no-router", profile="optimized",
                             disables=["router"], **common)
    assert "₹7,000" in optimized["answer"] and "[01_travel.md §1.1]" in optimized["answer"]
    assert "₹7,000" in baseline["answer"] and "[01_travel.md §1.1]" in baseline["answer"]
    assert baseline["input_tokens"] != optimized["input_tokens"]
    assert no_rerank["input_tokens"] > optimized["input_tokens"]
    assert no_router["model"] == "large"


def test_three_policy_gaps_refuse_on_real_corpus(tmp_path, monkeypatch):
    from ParchiAi.ask import run_question
    from ParchiAi.ingest import ingest

    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    index = tmp_path / "chroma"
    ingest(
        Path("data/policies/v1.0"),
        persist_dir=index,
        policy_version="v1.0",
    )
    prompts = [
        ("Can Northwind reimburse airfare for my pet on a business trip?", "L2", "Pune"),
        ("I am travelling to Mysuru. Which city tier hotel cap should I use?", "L3", "Bengaluru"),
        ("Can I get reimbursed for a traffic fine received while driving to a client?", "L2", "Delhi"),
    ]
    for index_number, (message, grade, city) in enumerate(prompts):
        result = run_question(
            message,
            profile="optimized",
            grade=grade,
            city=city,
            session_id=f"gap-{index_number}",
            fake=True,
            persist_dir=index,
            db_path=tmp_path / "sessions.sqlite",
            ledger_path=tmp_path / "ledger.sqlite",
        )
        assert result["refused"] is True
        assert result["answer"].startswith("Not covered in the current policy (v1.0).")


def test_audit_ledger_recomputes_all_ten_stages(tmp_path, monkeypatch):
    import yaml

    from ParchiAi.ledger import TurnLedger
    from scripts.audit_ledger import audit

    monkeypatch.delenv("ALLOW_PLACEHOLDER_PRICING", raising=False)
    pricing = {
        "currency": "INR",
        "usd_to_inr": 80,
        "baseline_model_rationale": "test fixture only",
        "models": {
            "small": {"input_per_1m_tokens_usd": 1.0, "output_per_1m_tokens_usd": 2.0},
            "large": {"input_per_1m_tokens_usd": 3.0, "output_per_1m_tokens_usd": 6.0},
        },
        "embeddings": {"local_compute_usd_per_1k_queries": 0.5},
        "reranker": {"local_compute_usd_per_1k_queries": 1.0},
        "infra": {
            "host_hourly_usd": 1.0,
            "measured_queries_per_hour": 100,
            "ingestion_usd_total": 5.0,
            "assumed_corpus_queries_lifetime": 1000,
        },
    }
    pricing_path = tmp_path / "pricing.yaml"
    pricing_path.write_text(yaml.safe_dump(pricing), encoding="utf-8")
    ledger = TurnLedger("audit", "turn", profile="optimized",
                        db_path=tmp_path / "ledger.sqlite", pricing=pricing)
    for stage in STAGES:
        if stage == "embed_query":
            ledger.record(stage, units=1, unit_name="query/1k")
        elif stage == "rerank":
            ledger.record(stage, units=1, unit_name="query/1k")
        elif stage == "generate":
            ledger.record(stage, model="small", input_tokens=1000,
                          output_tokens=100, token_source="provider")
        elif stage == "infra_alloc":
            ledger.infra_alloc()
        elif stage == "ingestion_alloc":
            ledger.ingestion_alloc()
        else:
            ledger.record(stage, units=0, unit_name="checks")
    ledger.finalize()
    assert audit(tmp_path / "ledger.sqlite", pricing_path) == (1, 10)
