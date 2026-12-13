from __future__ import annotations

import sqlite3
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ParchiAi import cache, memory, pipeline
from ParchiAi.ingest import split_policy_file
from ParchiAi.policy_tables import build_policy_facts, lookup_policy_fact
from ParchiAi.types import Chunk
from tests.fakes import fake_stages


FIXTURE_PRICING = "tests/b_pricing_fixture.yaml"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGES", "fake")
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    monkeypatch.setenv("PARCHIAI_PRICING_PATH", FIXTURE_PRICING)
    monkeypatch.setenv("PARCHIAI_SESSION_DB", str(tmp_path / "sessions.sqlite"))
    monkeypatch.setenv("PARCHIAI_LEDGER_DB", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setenv("PARCHIAI_POLICY_FACTS_DB", str(tmp_path / "policy_facts.sqlite"))
    monkeypatch.setenv("PARCHIAI_CACHE_BACKEND", "sqlite")
    monkeypatch.setenv("PROFILE", "optimized")
    cache.reset_cache()
    cache.configure_cache("sqlite", db_path=tmp_path / "cache.sqlite")
    monkeypatch.setattr(
        pipeline.llm,
        "embed",
        lambda texts, model=None: [[1.0, 0.0, 0.0] for _ in texts],
    )
    yield tmp_path
    cache.reset_cache()


def _session(session_id, *, grade="L3", city="Bengaluru", version="v1.0"):
    return memory.create_session(
        session_id, grade=grade, home_city=city, policy_version=version,
        db_path=Path(os.environ["PARCHIAI_SESSION_DB"]),
    )


def _run(session_id, message, profile="optimized", *, shadow=False):
    return pipeline.run_turn(
        session_id,
        message,
        profile,
        shadow=shadow,
        stages=fake_stages(),
    )


def test_paraphrase_miss_then_hit_returns_byte_identical_answer(runtime):
    _session("cache-pair")
    first = _run("cache-pair", "What is the hotel cap for L3 in Mumbai?")
    second = _run(
        "cache-pair", "What lodging cap applies to L3 in Mumbai?"
    )
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.answer.encode("utf-8") == first.answer.encode("utf-8")
    assert second.citations == first.citations
    assert "Policy version used: v1.0." in first.answer
    assert second.trace["cache_hit"] is True
    assert second.trace["route"] == "cache"


def test_existing_normal_session_moves_to_active_policy_version(runtime, monkeypatch):
    session_id = "policy-version-migration"
    _session(session_id, version="v1.0")
    settings = pipeline.load_settings()
    settings["policy_version"] = "v1.1"
    monkeypatch.setattr(pipeline, "load_settings", lambda: settings)

    result = _run(session_id, "I am based in Mumbai")
    session = memory.load_session(
        session_id,
        Path(os.environ["PARCHIAI_SESSION_DB"]),
        touch=False,
    )

    assert "Policy version used: v1.1." in result.answer
    assert session["policy_version"] == "v1.1"


def test_pipeline_returns_retrieval_rerank_route_and_verify_trace(runtime):
    _session("trace-pipeline")
    result = _run("trace-pipeline", "What is the hotel cap for L3 in Mumbai?")
    assert result.trace["retrieved_ids"]
    assert result.trace["reranked_ids"]
    assert result.trace["route"] in {"small", "large"}
    assert result.trace["verify_outcome"]["passed"] is True
    assert result.trace["retrieved_chunks"][0]["id"] == result.trace["retrieved_ids"][0]


def test_greeting_gets_friendly_reply_without_policy_retrieval_or_tbd(runtime):
    _session("simple-greeting")
    result = _run("simple-greeting", "hello, hello")
    assert result.answer.startswith("Hello!")
    assert "I can help with reimbursement policies" in result.answer
    assert "hello, hello" not in result.answer.casefold()
    assert result.citations == []
    assert result.route == "smalltalk"
    assert result.trace["model_selection"]["model_ref"] is None
    assert result.trace["trust_evidence"]["verification_status"] == "not_applicable"
    stages = {row.stage: row for row in result.stage_costs}
    assert stages["retrieve"].meta["skipped"] is True
    assert stages["generate"].meta["skipped"] is True
    assert "Policy version used:" not in result.answer


def test_greeting_with_how_are_you_is_handled_as_smalltalk(runtime):
    _session("polite-greeting")
    result = _run("polite-greeting", "Hello, how are you?")
    assert result.route == "smalltalk"
    assert result.citations == []
    assert result.refused is False
    assert "I'm doing well, thanks." in result.answer
    assert "Policy version used:" not in result.answer
    stages = {row.stage: row for row in result.stage_costs}
    assert stages["retrieve"].meta["skipped"] is True
    assert stages["generate"].meta["skipped"] is True


def test_unrelated_question_is_not_answered_with_generic_company_text(runtime):
    _session("out-of-domain-question")
    result = _run(
        "out-of-domain-question",
        "Tell me about the company's history?",
    )
    assert result.refused is True
    assert "I couldn't find this information in the official policy." in result.answer
    assert "According to the supplied policy" not in result.answer


@pytest.mark.parametrize("followup", ["What about meals?", "And meals?"])
def test_meals_plural_followup_switches_from_hotel_to_meal_policy(runtime, followup):
    session_id = f"hotel-then-meals-{followup.split()[0].casefold()}"
    _session(session_id)
    hotel = _run(
        session_id,
        "What is the hotel cap for L3 in Bengaluru?",
    )
    assert "₹7,000" in hotel.answer
    assert "[03_accommodation.md §3.2]" in hotel.answer

    meals = _run(session_id, followup)
    assert meals.entities["expense_type"] == "meal"
    assert not meals.refused
    assert "₹1,600" in meals.answer
    assert "[04_meals.md §4.1]" in meals.answer


def test_weekend_hotel_question_quotes_supported_rule_without_groq_retry(runtime):
    _session("weekend-hotel-rule")

    def unexpected_generate(bundle, model_ref, ledger):
        pytest.fail("retrieved exact weekend rule should not need a model retry")

    result = pipeline.run_turn(
        "weekend-hotel-rule",
        (
            "A Bengaluru business trip includes an extra hotel night over the weekend. "
            "Under what condition is that night allowed, and what approval do I need before booking?"
        ),
        "optimized",
        stages=fake_stages(generate_fn=unexpected_generate),
    )

    assert result.route == "policy_rule"
    assert result.refused is False
    assert "lowers the total airfare compared with returning before the weekend" in result.answer
    assert "manager approval before booking" in result.answer
    assert result.citations == ["03_accommodation.md §3.2"]
    assert result.trace["trust_evidence"]["verification_status"] == "passed"
    generation = next(row for row in result.stage_costs if row.stage == "generate")
    assert generation.meta["reason"] == "deterministic_policy_rule"


def _build_hotel_fact_index(runtime):
    source_chunks = split_policy_file(
        Path("data/policies/v1.0/03_accommodation.md"), policy_version="v1.0"
    )
    build_policy_facts(
        source_chunks,
        policy_version="v1.0",
        db_path=runtime / "policy_facts.sqlite",
    )
    fact = lookup_policy_fact(
        "hotel_cap_per_night",
        {"city_tier": "tier_1", "grade": "L3"},
        "v1.0",
        db_path=runtime / "policy_facts.sqlite",
    )
    source = next(chunk for chunk in source_chunks if chunk.id == fact["chunk_id"])
    return fact, source


def _retriever_for_chunk(source):
    def retrieve(query, policy_version, top_k, ledger):
        ledger.record("embed_query", units=1, unit_name="query/1k", token_source="n/a")
        ledger.record("retrieve", units=0, unit_name="chunks", token_source="n/a")
        return [Chunk(
            text=source.text,
            metadata=source.metadata,
            score=0.99,
            id=source.id,
        )][:top_k]
    return retrieve


def test_tier0_hotel_lookup_is_retrieved_grounded_and_zero_generation_tokens(runtime):
    fact, source = _build_hotel_fact_index(runtime)
    _session("tier0-hotel", grade="L3", city="Bengaluru")
    result = pipeline.run_turn(
        "tier0-hotel",
        "What is the hotel cap for L3 in Bengaluru?",
        "optimized",
        stages=fake_stages(retrieve_fn=_retriever_for_chunk(source)),
    )
    generation = [row for row in result.stage_costs if row.stage == "generate"]
    assert result.route == "tier0"
    assert "₹7,000" in result.answer
    assert "[03_accommodation.md §3.2]" in result.answer
    assert result.trace["retrieved_ids"] == [fact["chunk_id"]]
    assert len(generation) == 1
    assert generation[0].input_tokens == generation[0].output_tokens == 0
    assert generation[0].cost_inr == generation[0].cost_usd == 0
    assert generation[0].meta["route"] == "tier0"
    with sqlite3.connect(runtime / "ledger.sqlite") as connection:
        routes = connection.execute(
            "SELECT route FROM ledger WHERE session_id='tier0-hotel' AND stage='turn_summary'"
        ).fetchone()
    assert routes[0] == "tier0"


def test_tier0_expands_grounded_elliptical_meal_followup(runtime):
    source_chunks = split_policy_file(
        Path("data/policies/v1.0/04_meals.md"), policy_version="v1.0"
    )
    build_policy_facts(
        source_chunks,
        policy_version="v1.0",
        db_path=runtime / "policy_facts.sqlite",
    )
    fact = lookup_policy_fact(
        "meal_per_diem",
        {"city_tier": "tier_1", "grade": "L3"},
        "v1.0",
        db_path=runtime / "policy_facts.sqlite",
    )
    source = next(chunk for chunk in source_chunks if chunk.id == fact["chunk_id"])
    session_id = "tier0-meal-followup"
    _session(session_id, grade="L3", city="Bengaluru")
    prior_question = "What is the hotel cap for L3 in Bengaluru?"
    prior_entities = memory.update_entities(
        session_id,
        prior_question,
        profile={"grade": "L3"},
        db_path=runtime / "sessions.sqlite",
    )
    memory.append_turn(
        session_id,
        "user",
        prior_question,
        resolved_entities=prior_entities,
        db_path=runtime / "sessions.sqlite",
    )
    memory.append_turn(
        session_id,
        "assistant",
        "The hotel cap is ₹7,000 per night.",
        resolved_entities=prior_entities,
        db_path=runtime / "sessions.sqlite",
    )

    result = pipeline.run_turn(
        session_id,
        "And meals?",
        "optimized",
        stages=fake_stages(retrieve_fn=_retriever_for_chunk(source)),
    )

    assert result.route == "tier0"
    assert "₹1,600" in result.answer
    assert result.citations == ["04_meals.md §4.1"]
    generate = next(row for row in result.stage_costs if row.stage == "generate")
    assert generate.input_tokens == generate.output_tokens == 0


@pytest.mark.parametrize(
    "message,disable_tier0",
    [
        ("What is the hotel cap if I add an extra night in Bengaluru?", False),
        ("I am L3 and my hotel in Hyderabad costs ₹5,000 per night. Is all of that within the cap?", False),
        ("What is the hotel cap for L3 in Bengaluru?", True),
    ],
)
def test_conditional_and_no_tier0_fall_through_to_llm_path(
    runtime, monkeypatch, message, disable_tier0
):
    _, source = _build_hotel_fact_index(runtime)
    _session(f"tier0-fallback-{disable_tier0}", grade="L3", city="Bengaluru")
    if disable_tier0:
        monkeypatch.setenv("PARCHIAI_DISABLE", "no_tier0")
    result = pipeline.run_turn(
        f"tier0-fallback-{disable_tier0}",
        message,
        "optimized",
        stages=fake_stages(retrieve_fn=_retriever_for_chunk(source)),
    )
    generation = [row for row in result.stage_costs if row.stage == "generate"]
    assert result.route == "llm"
    assert len(generation) == 1
    assert generation[0].output_tokens > 0
    assert generation[0].meta.get("route") != "tier0"


def test_scope_isolation_keeps_grade_specific_answers(runtime):
    _session("scope-L3", grade="L3")
    original = _run("scope-L3", "What is the hotel cap for L3 in Mumbai?")
    assert "₹7,000" in original.answer
    for grade, expected in (("L1", "₹4,500"), ("L4", "₹10,000")):
        _session(f"scope-{grade}", grade=grade)
        result = _run(
            f"scope-{grade}", f"What is the hotel cap for me in Mumbai?"
        )
        assert result.cache_hit is False
        assert expected in result.answer


def test_policy_version_change_invalidates_cache(runtime):
    _session("policy-v1", grade="L3", version="v1.0")
    first = _run("policy-v1", "What is the hotel cap for me in Mumbai?")
    _session("policy-v2", grade="L3", version="v2.0")
    second = _run("policy-v2", "What is the hotel cap for me in Mumbai?")
    assert first.cache_hit is False
    assert second.cache_hit is False


def test_no_cache_disable_switch_cannot_hit_or_store(runtime, monkeypatch):
    _session("disabled-cache", grade="L3")
    first = _run("disabled-cache", "What is the hotel cap for L3 in Mumbai?")
    assert not first.cache_hit
    with sqlite3.connect(runtime / "cache.sqlite") as connection:
        before_count = connection.execute(
            "SELECT COUNT(*) FROM semantic_cache"
        ).fetchone()[0]

    monkeypatch.setenv("PARCHIAI_DISABLE", "no_cache")
    second = _run("disabled-cache", "What is the hotel cap for L3 in Mumbai?")
    with sqlite3.connect(runtime / "cache.sqlite") as connection:
        after_count = connection.execute(
            "SELECT COUNT(*) FROM semantic_cache"
        ).fetchone()[0]
    assert not second.cache_hit
    assert before_count == after_count


def test_low_confidence_signals_are_passed_to_verifier(runtime):
    observed = {}

    def retrieve_missing(query, policy_version, top_k, ledger):
        ledger.record("embed_query", units=1, unit_name="query/1k", token_source="n/a")
        ledger.last_signals["retrieve_low_confidence"] = True
        ledger.last_signals["nearest_sections"] = [
            {"file": "04_meals.md", "section_number": "4.1", "score": 0.2}
        ]
        ledger.record(
            "retrieve", units=0, unit_name="chunks", token_source="n/a",
            meta={"low_confidence": True},
        )
        return []

    def verify_low_confidence(answer, bundle, ledger):
        observed.update(bundle.meta)
        ledger.record("verify", units=0, unit_name="checks", token_source="n/a")
        return SimpleNamespace(
            answer=(
                "Not covered in the current policy (v1.0). "
                "Closest sections: 04_meals.md §4.1"
            ),
            citations=["04_meals.md §4.1"],
            refused=True,
            passed=True,
        )

    _session("low-confidence")
    result = pipeline.run_turn(
        "low-confidence",
        "What is this rule?",
        "optimized",
        stages=fake_stages(
            retrieve_fn=retrieve_missing,
            verify_fn=verify_low_confidence,
        ),
    )
    assert result.refused
    assert "[04_meals.md §4.1]" in result.answer
    assert observed["low_confidence"] is True
    assert observed["retrieve_low_confidence"] is True
    assert observed["nearest_sections"] == [
        {"file": "04_meals.md", "section_number": "4.1", "score": 0.2}
    ]


def test_shadow_does_not_mutate_session_or_cache(runtime):
    _session("shadow")
    normal = _run("shadow", "What is the hotel cap for L3 in Mumbai?")
    assert normal.total_cost_inr > 0
    before = memory.load_session(
        "shadow", db_path=runtime / "sessions.sqlite", touch=False
    )
    before_turns = memory.recent_turns(
        "shadow", db_path=runtime / "sessions.sqlite"
    )
    with sqlite3.connect(runtime / "cache.sqlite") as connection:
        cache_count = connection.execute(
            "SELECT COUNT(*) FROM semantic_cache"
        ).fetchone()[0]

    shadow = _run(
        "shadow", "What is the hotel cap for L3 in Mumbai?",
        profile="baseline", shadow=True,
    )
    after = memory.load_session(
        "shadow", db_path=runtime / "sessions.sqlite", touch=False
    )
    after_turns = memory.recent_turns(
        "shadow", db_path=runtime / "sessions.sqlite"
    )
    with sqlite3.connect(runtime / "cache.sqlite") as connection:
        after_cache_count = connection.execute(
            "SELECT COUNT(*) FROM semantic_cache"
        ).fetchone()[0]
    with sqlite3.connect(runtime / "ledger.sqlite") as connection:
        shadow_rows = connection.execute(
            "SELECT COUNT(*) FROM ledger WHERE shadow=1"
        ).fetchone()[0]

    assert shadow.total_cost_inr > 0
    assert before["last_seen"] == after["last_seen"]
    assert before["turn_count"] == after["turn_count"]
    assert before_turns == after_turns
    assert cache_count == after_cache_count
    assert shadow_rows > 0


def test_clarification_and_entity_carry_over_through_pipeline(runtime):
    _session("clarification")
    first = _run("clarification", "What is my hotel cap?")
    assert first.clarification_requested
    assert first.answer == (
        "Which city is the business expense for?\n\nPolicy version used: v1.0."
    )
    assert first.citations == []

    _run("clarification", "In Bengaluru")
    answer = _run("clarification", "What is the cap?")
    assert not answer.clarification_requested
    assert answer.entities["city"] == "Bengaluru"
    assert answer.entities["grade"] == "L3"
    assert "₹7,000" in answer.answer
    assert "[03_accommodation.md §3.2]" in answer.answer


def test_restart_reloads_slots_and_all_non_shadow_stages_have_rows(runtime):
    _session("restart")
    _run("restart", "I’m L3, travelling to Mumbai for 3 nights")
    answer = _run("restart", "What is my hotel cap?")
    assert answer.entities["city"] == "Mumbai"
    assert answer.entities["grade"] == "L3"
    restored = memory.load_session(
        "restart", db_path=runtime / "sessions.sqlite", touch=False
    )
    assert restored["entities"]["city"] == "Mumbai"
    assert restored["entities"]["grade"] == "L3"
    with sqlite3.connect(runtime / "ledger.sqlite") as connection:
        stages = {
            row[0] for row in connection.execute(
                "SELECT DISTINCT stage FROM ledger WHERE shadow=0"
            )
        }
    assert {
        "embed_query", "cache_lookup", "rewrite", "retrieve", "rerank",
        "context_compress", "generate", "verify", "infra_alloc", "ingestion_alloc",
    } <= stages
    assert answer.total_cost_inr > 0


def test_known_policy_gap_is_a_cited_refusal(runtime):
    _session("gap")
    result = _run("gap", "Can I claim pet travel?")
    assert result.refused
    assert "Not covered in the current policy (v1.0)" in result.answer
    assert "[02_travel.md §2.1]" in result.answer
