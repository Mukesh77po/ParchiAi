from __future__ import annotations

from types import SimpleNamespace

import pytest

from ParchiAi import rewrite


class CaptureLedger:
    def __init__(self):
        self.calls = []

    def record(self, stage, **kwargs):
        self.calls.append((stage, kwargs))


def _response(content):
    return SimpleNamespace(
        content=content,
        usage={"prompt_tokens": 21, "completion_tokens": 9},
        token_source="provider",
    )


def test_standalone_first_turn_does_not_call_model(monkeypatch):
    calls = []
    monkeypatch.setattr(rewrite.llm, "chat", lambda *args, **kwargs: calls.append(args))
    query = "What is the hotel cap for L3 in Bengaluru?"
    assert rewrite.rewrite(query, {"_turn_count": 1}, None) == query
    assert calls == []


@pytest.mark.parametrize("query", ["What about meals?", "And meals?"])
def test_meal_followup_expands_from_employee_slots_without_model(monkeypatch, query):
    calls = []
    monkeypatch.setattr(rewrite.llm, "chat", lambda *args, **kwargs: calls.append(args))
    ledger = CaptureLedger()
    rewritten = rewrite.rewrite(
        query,
        {
            "_turn_count": 2,
            "expense_type": "meal",
            "grade": "L3",
            "city": "Bengaluru",
            "city_tier": "Tier-1",
        },
        ledger,
    )
    assert rewritten == "What is the meal per diem for L3 in Bengaluru?"
    assert calls == []
    assert ledger.calls[0][0] == "rewrite"
    assert ledger.calls[0][1]["meta"]["strategy"] == "employee_slots"
    assert ledger.calls[0][1]["meta"]["model_call"] is False


@pytest.mark.parametrize(
    "query,entities",
    [
        ("And for Mumbai?", {"city": "Mumbai", "_turn_count": 1}),
        ("What about L4?", {"grade": "L4", "_turn_count": 1}),
        ("What is the cap?", {"_turn_count": 2}),
    ],
)
def test_elliptical_or_multiturn_query_rewrites_with_only_entity_slots(
    monkeypatch, query, entities
):
    seen = {}

    def chat(messages, **kwargs):
        seen["messages"] = messages
        seen["kwargs"] = kwargs
        return _response("What is the applicable hotel cap for L4 in Mumbai?")

    monkeypatch.setattr(rewrite.llm, "chat", chat)
    ledger = CaptureLedger()
    rewritten = rewrite.rewrite(query, entities, ledger)
    assert rewritten == "What is the applicable hotel cap for L4 in Mumbai?"
    assert seen["kwargs"]["model"] == "small"
    assert seen["kwargs"]["max_tokens"] == 60
    assert len(seen["messages"]) == 2
    assert "resolved_entities" in seen["messages"][1]["content"]
    assert "raw transcript" not in seen["messages"][1]["content"]
    assert ledger.calls[0][0] == "rewrite"
    assert ledger.calls[0][1]["token_source"] == "provider"


@pytest.mark.parametrize("content", ["", "I am uncertain.", "x" * 501])
def test_low_confidence_rewrite_falls_back_to_raw_query(monkeypatch, content):
    query = "And for Mumbai?"
    monkeypatch.setattr(rewrite.llm, "chat", lambda *args, **kwargs: _response(content))
    ledger = CaptureLedger()
    assert rewrite.rewrite(query, {"city": "Mumbai"}, ledger) == query
    assert ledger.calls[0][1]["meta"]["low_confidence"] is True


def test_rewrite_provider_failure_never_blocks_turn(monkeypatch):
    query = "And for Mumbai?"

    def fail(*args, **kwargs):
        raise TimeoutError("test")

    monkeypatch.setattr(rewrite.llm, "chat", fail)
    ledger = CaptureLedger()
    assert rewrite.rewrite(query, {"city": "Mumbai"}, ledger) == query
    assert ledger.calls[0][1]["meta"]["error"] == "TimeoutError"
