from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_eval


def test_frozen_checksum_matches_human_approved_eval():
    actual, expected, matches = run_eval.verify_frozen_eval()
    assert matches
    assert actual == expected
    assert len(actual) == 64


def test_modified_eval_is_rejected_unless_override_is_explicit(tmp_path):
    questions = tmp_path / "questions.jsonl"
    frozen = tmp_path / "FROZEN.sha256"
    questions.write_text('{"id":"Q"}\n', encoding="utf-8")
    frozen.write_text(("0" * 64) + "  questions.jsonl\n", encoding="utf-8")
    with pytest.raises(run_eval.EvalFreezeError, match="checksum differs"):
        run_eval.verify_frozen_eval(questions, frozen)

    actual, expected, matches = run_eval.verify_frozen_eval(
        questions, frozen, allow_modified=True
    )
    assert len(actual) == 64
    assert expected == "0" * 64
    assert not matches


def test_missing_freeze_refuses_by_default(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"id":"Q"}\n', encoding="utf-8")
    with pytest.raises(run_eval.EvalFreezeError, match="freeze checksum is missing"):
        run_eval.verify_frozen_eval(questions, tmp_path / "absent.sha256")


def test_deterministic_clarification_does_not_require_policy_citation():
    item = {
        "expected": {
            "type": "clarification",
            "answer_contains": ["Which city"],
            "must_not_say": ["assuming"],
            "citation": {"file": "03_accommodation.md", "section": "3.2"},
        }
    }
    result = SimpleNamespace(
        answer="Which city is the business expense for?",
        citations=[],
        refused=False,
        clarification_requested=True,
    )
    score = run_eval.deterministic_score(item, result)
    assert score["correct"]
    assert score["clarification_correct"]
    assert score["citation_correct"]


def test_fake_judge_output_is_explicitly_unscored():
    item = {"id": "Q", "turns": ["What is covered?"], "expected": {}}
    result, input_tokens, output_tokens, source = run_eval._judge(
        "fake", item, "Example answer.", "Rubric", 2026
    )
    assert result["quality"] == "not_scored"
    assert input_tokens > 0
    assert output_tokens > 0
    assert source == "estimated"


def test_judge_cost_is_tbd_for_placeholder_pricing():
    pricing = {"_placeholder_pricing": True, "usd_to_inr": 80}
    assert run_eval._judge_cost(pricing, 100, 50) == (None, None)
