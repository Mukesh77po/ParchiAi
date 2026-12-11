from __future__ import annotations

import sqlite3
import os
from pathlib import Path

import pytest

from ParchiAi import cache, memory, pipeline
from tests.fakes import fake_stages


FIXTURE_PRICING = "tests/b_pricing_fixture.yaml"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGES", "fake")
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    monkeypatch.setenv("PARCHIAI_PRICING_PATH", FIXTURE_PRICING)
    monkeypatch.setenv("PARCHIAI_SESSION_DB", str(tmp_path / "sessions.sqlite"))
    monkeypatch.setenv("PARCHIAI_LEDGER_DB", str(tmp_path / "ledger.sqlite"))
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
    assert first.answer == "Which city is the business expense for?"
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
