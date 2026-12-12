from __future__ import annotations

from scripts.prompt6_grid import GRID, _select
from scripts.prompt6_report import build_report
from ParchiAi.config import load_settings
from pathlib import Path


def test_prompt6_grid_profiles_are_configured():
    profiles = load_settings()["profiles"]
    assert all(name in profiles for name in GRID)
    assert profiles["small_only"].get("escalation_model") is None


def test_fake_or_unpriced_runs_cannot_select_a_product_configuration():
    point = {
        "profile": "baseline_mid",
        "pricing_reportable": False,
        "accuracy": 1.0,
        "mean_cost_inr_per_dev_conversation": 0.01,
    }
    chosen, reason = _select([point], "fake")
    assert chosen is None
    assert "diagnostic" in reason


def test_selection_rule_applies_accuracy_floor_and_interval_tiebreak():
    points = [
        {
            "profile": "baseline_mid",
            "pricing_reportable": True,
            "accuracy": 0.95,
            "accuracy_ci95": {"low": 0.80, "high": 0.99},
            "mean_cost_inr_per_dev_conversation": 1.0,
        },
        {
            "profile": "below-absolute-floor",
            "pricing_reportable": True,
            "accuracy": 0.89,
            "accuracy_ci95": {"low": 0.75, "high": 0.96},
            "mean_cost_inr_per_dev_conversation": 0.1,
        },
        {
            "profile": "lower-accuracy-bound",
            "pricing_reportable": True,
            "accuracy": 0.94,
            "accuracy_ci95": {"low": 0.82, "high": 0.98},
            "mean_cost_inr_per_dev_conversation": 0.4,
        },
        {
            "profile": "higher-accuracy-bound",
            "pricing_reportable": True,
            "accuracy": 0.94,
            "accuracy_ci95": {"low": 0.86, "high": 0.99},
            "mean_cost_inr_per_dev_conversation": 0.4,
        },
    ]
    chosen, _ = _select(points, "live")
    assert chosen == "higher-accuracy-bound"


def test_prompt6_report_marks_missing_test_data_and_fixed_budget(tmp_path):
    root = Path(__file__).resolve().parents[1]
    text, metadata = build_report(tmp_path, root)
    assert "₹1.00 ($0.011)" in text
    assert "v1 was run before v2 existed" in text
    assert "no eligible frozen v2 test run" in text
    assert "TBD" in text
    assert metadata["generated_by"] == "scripts/prompt6_report.py"
