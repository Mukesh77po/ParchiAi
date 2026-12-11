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
        saving = (
            ablated_cost - optimized_cost
            if ablated_cost is not None and optimized_cost is not None
            else None
        )
        saving_usd = (
            ablated_usd - optimized_usd
            if ablated_usd is not None and optimized_usd is not None
            else None
        )
        accuracy_delta = (
            optimized_accuracy - ablated_accuracy
            if optimized_accuracy is not None and ablated_accuracy is not None
            else None
        )
        records.append({
            "ablation": name,
            "available": ablated is not None,
            "mean_cost_per_eval_conversation_inr": ablated_cost,
            "mean_cost_per_eval_conversation_display": (
                fmt_money(ablated_cost) if ablated_cost is not None else "TBD"
            ),
            "marginal_saving_vs_optimized_inr": saving,
            "marginal_saving_vs_optimized_display": (
                fmt_money(saving, saving_usd)
                if saving is not None and saving_usd is not None else "TBD"
            ),
            "accuracy": ablated_accuracy,
            "accuracy_delta_vs_ablation": accuracy_delta,
            "accuracy_delta_display": (
                f"{accuracy_delta * 100:+.1f} pp" if accuracy_delta is not None else "TBD"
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
