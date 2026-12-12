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


def test_held_out_test_split_requires_final_flag(tmp_path):
    with pytest.raises(ValueError, match="requires --final"):
        run_eval.evaluate(
            profile="optimized",
            split="test",
            eval_path=tmp_path / "questions_v2.jsonl",
            frozen_path=tmp_path / "FROZEN_v2.sha256",
        )


def test_test_split_log_records_once_per_profile(tmp_path):
    log_path = tmp_path / "test_split_runs.log"
    assert run_eval._append_test_run(log_path, "optimized") == 1
    entry = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert set(entry) == {"timestamp", "profile", "git_sha", "flag"}
    assert entry["flag"] == "--final"
    with pytest.raises(ValueError, match="already used"):
        run_eval._append_test_run(log_path, "optimized")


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
    result, input_tokens, output_tokens, source, replayed = run_eval._judge(
        "fake", item, "Example answer.", "Rubric", 2026
    )
    assert result["quality"] == "not_scored"
    assert input_tokens > 0
    assert output_tokens > 0
    assert source == "estimated"
    assert replayed is False


def test_judge_cost_is_tbd_for_placeholder_pricing():
    pricing = {"_placeholder_pricing": True, "usd_to_inr": 80}
    assert run_eval._judge_cost(pricing, 100, 50) == (None, None)


def test_eval_summary_exposes_reconciliation_and_scale_metrics(tmp_path):
    run = {
        "profile": "optimized",
        "eval_frozen": True,
        "llm_mode": "replay",
        "pricing_reportable": True,
        "aggregate": {
            "accuracy": 0.9,
            "mean_latency_ms_per_conversation": 1234.0,
            "mean_latency_ms_ci95": {"low": 1000.0, "high": 1500.0},
        },
        "items": [
            {
                "type": "paraphrase",
                "cache_hit": True,
                "total_cost_inr": 1.25,
                "total_cost_usd": 0.0125,
                "stage_costs": [
                    {"stage": "generate", "model": "small", "escalated": False}
                ],
            }
        ],
    }
    (tmp_path / "eval_optimized.json").write_text(
        json.dumps(run), encoding="utf-8"
    )
    run_eval._write_eval_summary(tmp_path)
    summary = json.loads((tmp_path / "eval_summary.json").read_text(encoding="utf-8"))
    optimized = summary["profiles"]["optimized"]
    assert optimized["mean_cost_inr_per_conversation"] == 1.25
    assert optimized["optimized_cost_usd_per_conversation"] == 0.0125
    assert optimized["cache_hit_rate_paraphrase_percent"] == 100
    assert optimized["small_model_handle_rate_percent"] == 100
    assert optimized["mean_latency_ms_per_conversation"] == 1234.0
    assert optimized["mean_latency_ms_ci95"] == {
        "low": 1000.0, "high": 1500.0,
    }


def test_limited_fakellm_run_writes_only_nonreportable_evidence(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    report = run_eval.evaluate(
        profile="optimized",
        limit=1,
        llm_mode="fake",
        judge_mode="none",
        output_dir=tmp_path / "out",
    )
    assert report["eval_frozen"] is True
    assert report["aggregate"]["count"] == 1
    assert report["pricing_reportable"] is False
    assert report["items"][0]["total_cost_inr"] is None
    assert "retrieved_ids" in report["items"][0]["trace"]
    assert "reranked_ids" in report["items"][0]["trace"]
    assert "verify_outcome" in report["items"][0]["trace"]
    assert report["items"][0]["trace"]["final_answer"] == report["items"][0]["answer"]
    assert (tmp_path / "out" / "eval_optimized.json").exists()
    assert (tmp_path / "out" / "eval_summary.json").exists()
    assert (tmp_path / "out" / "eval_answers.jsonl").exists()
    assert (tmp_path / "out" / "quality_report.json").exists()
