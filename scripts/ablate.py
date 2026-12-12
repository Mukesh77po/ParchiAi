"""OWNER: B — compare optimized eval output with its five one-feature ablations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.types import fmt_money
from ParchiAi.stats import (
    bootstrap_mean_interval,
    mcnemar_exact,
    paired_bootstrap_difference,
)


ABLATIONS = ("no_cache", "no_rerank", "no_router", "no_compression", "full_history")
OUT_DIR = ROOT / "out"


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _mean_cost(report: dict[str, Any] | None, currency: str) -> float | None:
    if not report or not report.get("pricing_reportable"):
        return None
    values = [
        item.get(f"total_cost_{currency}")
        for item in report.get("items", [])
    ]
    if not values or any(not isinstance(value, (int, float)) for value in values):
        return None
    return sum(float(value) for value in values) / len(values)


def _accuracy(report: dict[str, Any] | None) -> float | None:
    if not report or report.get("llm_mode") == "fake":
        return None
    value = (report.get("aggregate") or {}).get("accuracy")
    return float(value) if isinstance(value, (int, float)) else None


def _paired(report_a, report_b):
    if not report_a or not report_b:
        return None
    left = {item.get("id"): item for item in report_a.get("items", [])}
    right = {item.get("id"): item for item in report_b.get("items", [])}
    if not left or set(left) != set(right):
        return None
    return [(left[qid], right[qid]) for qid in sorted(left)]


def _money_delta(delta, fx_delta) -> str:
    if not delta or not fx_delta:
        return "TBD"
    mean, interval = delta
    mean_usd, interval_usd = fx_delta
    return (
        f"{fmt_money(mean, mean_usd)} (95% paired bootstrap CI "
        f"{fmt_money(interval[0], interval_usd[0])}–"
        f"{fmt_money(interval[1], interval_usd[1])})"
    )


def _mean_money(inr_values: list[float], usd_values: list[float]) -> str:
    if not inr_values or len(inr_values) != len(usd_values):
        return "TBD"
    inr_ci = bootstrap_mean_interval(inr_values)
    usd_ci = bootstrap_mean_interval(usd_values)
    if inr_ci is None or usd_ci is None:
        return "TBD"
    return (
        f"{fmt_money(sum(inr_values) / len(inr_values), sum(usd_values) / len(usd_values))} "
        f"(95% bootstrap CI {fmt_money(inr_ci[0], usd_ci[0])}–"
        f"{fmt_money(inr_ci[1], usd_ci[1])})"
    )


def build_ablation_report(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    optimized = _load(out_dir / "eval_optimized.json")
    records = []
    for name in ABLATIONS:
        ablated = _load(out_dir / f"eval_optimized_{name}.json")
        optimized_cost = _mean_cost(optimized, "inr")
        ablated_cost = _mean_cost(ablated, "inr")
        optimized_usd = _mean_cost(optimized, "usd")
        ablated_usd = _mean_cost(ablated, "usd")
        optimized_accuracy = _accuracy(optimized)
        ablated_accuracy = _accuracy(ablated)
        pairs = _paired(optimized, ablated)
        saving_result = saving_usd_result = accuracy_result = None
        exact_p = None
        if pairs:
            try:
                if optimized.get("pricing_reportable") and ablated.get("pricing_reportable"):
                    optimized_inr = [float(a["total_cost_inr"]) for a, _ in pairs]
                    ablated_inr = [float(b["total_cost_inr"]) for _, b in pairs]
                    optimized_usd = [float(a["total_cost_usd"]) for a, _ in pairs]
                    ablated_usd = [float(b["total_cost_usd"]) for _, b in pairs]
                    saving_result = paired_bootstrap_difference(optimized_inr, ablated_inr)
                    saving_usd_result = paired_bootstrap_difference(optimized_usd, ablated_usd)
                if optimized_accuracy is not None and ablated_accuracy is not None:
                    optimized_correct = [
                        bool(a.get("deterministic", {}).get("correct")) for a, _ in pairs
                    ]
                    ablated_correct = [
                        bool(b.get("deterministic", {}).get("correct")) for _, b in pairs
                    ]
                    accuracy_result = paired_bootstrap_difference(
                        ablated_correct, optimized_correct
                    )
                    exact_p = mcnemar_exact(ablated_correct, optimized_correct)
            except (KeyError, TypeError, ValueError):
                pass
        mean_inr_values = [
            float(item["total_cost_inr"])
            for item in (ablated or {}).get("items", [])
            if isinstance(item.get("total_cost_inr"), (int, float))
        ]
        mean_usd_values = [
            float(item["total_cost_usd"])
            for item in (ablated or {}).get("items", [])
            if isinstance(item.get("total_cost_usd"), (int, float))
        ]
        mean_cost_ci = bootstrap_mean_interval(mean_inr_values) if mean_inr_values else None
        mean_cost_ci_usd = bootstrap_mean_interval(mean_usd_values) if mean_usd_values else None
        accuracy_delta = accuracy_result[0] if accuracy_result else None
        records.append({
            "ablation": name,
            "available": ablated is not None,
            "mean_cost_per_eval_conversation_inr": ablated_cost,
            "mean_cost_per_eval_conversation_display": (
                _mean_money(mean_inr_values, mean_usd_values)
            ),
            "mean_cost_ci95_inr": (
                {"low": mean_cost_ci[0], "high": mean_cost_ci[1]}
                if mean_cost_ci else None
            ),
            "mean_cost_ci95_usd": (
                {"low": mean_cost_ci_usd[0], "high": mean_cost_ci_usd[1]}
                if mean_cost_ci_usd else None
            ),
            "marginal_saving_vs_optimized_inr": (
                saving_result[0] if saving_result else None
            ),
            "marginal_saving_vs_optimized_display": (
                _money_delta(saving_result, saving_usd_result)
            ),
            "accuracy": ablated_accuracy,
            "accuracy_delta_vs_ablation": accuracy_delta,
            "accuracy_delta_display": (
                f"{accuracy_delta * 100:+.1f} pp "
                f"(95% paired bootstrap CI {accuracy_result[1][0] * 100:+.1f} to "
                f"{accuracy_result[1][1] * 100:+.1f} pp; exact McNemar p={exact_p:.4g})"
                if accuracy_result is not None and exact_p is not None else "TBD"
            ),
        })
    result = {
        "optimized_run_available": optimized is not None,
        "pricing_reportable": bool(optimized and optimized.get("pricing_reportable")),
        "caveat": "Ablation averages are over the available evaluation conversations, not a five-turn demo.",
        "ablations": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    result = build_ablation_report(args.out_dir)
    for item in result["ablations"]:
        print(
            f"{item['ablation']}: marginal saving "
            f"{item['marginal_saving_vs_optimized_display']}; "
            f"accuracy delta {item['accuracy_delta_display']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
