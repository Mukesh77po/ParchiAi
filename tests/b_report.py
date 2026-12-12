from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.make_report import build_report


ROOT = Path(__file__).resolve().parents[1]


def test_report_emits_tbd_without_measurement_files(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    output = tmp_path / "out"
    report, writeup = build_report(output, tmp_path)

    assert "Five-turn conversation cost" in report
    assert "| baseline_mid | anthropic/claude-sonnet-5-5 | TBD | TBD |" in report
    assert "Five-turn optimized conversation:** TBD" in report
    assert "TBD" in report
    assert "TBD" in writeup
    assert (output / "cost_report.md").exists()
    assert (tmp_path / "WRITEUP.md").exists()


def test_report_uses_wilson_and_paired_bootstrap_intervals(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    (tmp_path / "data" / "eval").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "eval" / "questions.jsonl", tmp_path / "data" / "eval")
    shutil.copy2(ROOT / "data" / "eval" / "FROZEN.sha256", tmp_path / "data" / "eval")
    output = tmp_path / "out"
    for profile in ("baseline_mid", "baseline_frontier", "optimized"):
        optimized = profile == "optimized"
        items = [
            {
                "id": "Q1", "type": "single_turn",
                "deterministic": {"correct": True, "grounded": True},
                "total_cost_inr": 0.8 if optimized else 1.0,
                "total_cost_usd": 0.01 if optimized else 0.0125,
                "stage_costs": [],
            },
            {
                "id": "Q2", "type": "single_turn",
                "deterministic": {"correct": optimized, "grounded": True},
                "total_cost_inr": 2.2 if optimized else 2.0,
                "total_cost_usd": 0.0275 if optimized else 0.025,
                "stage_costs": [],
            },
        ]
        run = {
            "profile": profile,
            "split": "dev",
            "eval_frozen": True,
            "llm_mode": "replay",
            "pricing_reportable": True,
            "aggregate": {
                "count": 2,
                "correct": sum(item["deterministic"]["correct"] for item in items),
                "accuracy": sum(item["deterministic"]["correct"] for item in items) / 2,
                "grounded": 1.0,
                "by_type": {
                    "single_turn": {
                        "count": 2,
                        "correct": sum(item["deterministic"]["correct"] for item in items),
                        "grounded": 2,
                        "refusal_correct": 0,
                        "clarification_correct": 0,
                    }
                },
            },
            "items": items,
            "stage_totals": {},
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / f"eval_{profile}.json").write_text(
            json.dumps(run), encoding="utf-8"
        )
    report, _ = build_report(output, tmp_path)
    assert "95% Wilson CI" in report
    assert "95% bootstrap CI" in report
    assert "95% paired bootstrap CI" in report
    assert "exact McNemar p=" in report
