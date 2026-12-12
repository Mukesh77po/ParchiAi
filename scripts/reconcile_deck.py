"""Compare Round 1 deck sentences with measured `out/` artifacts.

Missing or placeholder-pricing metrics remain TBD. This script never substitutes
the values written in docs/deck_claims.yaml for measurements.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import PRICING_PATH, load_pricing
from ParchiAi.types import fmt_money

DEFAULT_CLAIMS = ROOT / "docs" / "deck_claims.yaml"
DEFAULT_OUTPUT = ROOT / "out" / "deck_reconciliation.md"
METRIC_ALIASES = {
    "baseline_cost_inr_per_conversation": {
        "baseline_cost_inr_per_conversation", "baseline_mid_cost_inr_per_conversation",
        "cost_inr_per_conversation", "average_conversation_cost_inr",
        "avg_conversation_cost_inr", "mean_cost_inr_per_conversation",
        "cost_per_conversation_inr",
    },
    "baseline_cost_usd_per_conversation": {
        "baseline_cost_usd_per_conversation", "baseline_mid_cost_usd_per_conversation",
        "cost_usd_per_conversation", "average_conversation_cost_usd",
        "avg_conversation_cost_usd", "mean_cost_usd_per_conversation",
        "cost_per_conversation_usd",
    },
    "optimized_cost_inr_per_conversation": {
        "optimized_cost_inr_per_conversation", "optimized_average_conversation_cost_inr",
        "optimized_avg_cost_inr", "optimized_cost_per_conversation_inr",
    },
    "optimized_cost_usd_per_conversation": {
        "optimized_cost_usd_per_conversation", "optimized_average_conversation_cost_usd",
        "optimized_avg_cost_usd", "optimized_cost_per_conversation_usd",
    },
    "savings_percent": {
        "savings_percent", "cost_savings_percent", "cost_reduction_percent",
        "reduction_percent", "savings_pct",
    },
    "paraphrase_cache_hit_rate_percent": {
        "paraphrase_cache_hit_rate_percent", "cache_hit_rate_paraphrase_percent",
        "paraphrase_cache_hit_rate", "cache_hit_rate_paraphrase",
    },
    "small_model_handle_rate_percent": {
        "small_model_handle_rate_percent", "small_model_handle_rate",
        "small_model_rate", "small_model_no_escalation_rate",
    },
    "optimized_accuracy_percent": {
        "optimized_accuracy_percent", "optimized_accuracy", "accuracy_optimized",
        "accuracy_percent",
    },
}


def _norm(key: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).casefold())


def _read_json_artifacts(out_dir: Path) -> list[tuple[Path, Any]]:
    candidates = (
        "eval_summary.json", "evaluation_summary.json", "eval_results.json",
        "run_eval.json", "report.json", "cost_report.json",
        "cache_curve.json", "ablation_results.json", "scale_model.json",
        "grid_summary.json",
    )
    artifacts = []
    for name in candidates:
        path = out_dir / name
        if path.exists():
            try:
                artifacts.append((path, json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                continue
    for path in sorted(out_dir.glob("eval/**/*.json")):
        try:
            artifacts.append((path, json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            continue
    return artifacts


def _profile_nodes(value: Any, profile_names: set[str]) -> list[Any]:
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            if _norm(key) in {_norm(name) for name in profile_names}:
                found.append(child)
            if isinstance(child, dict) and _norm(child.get("profile", "")) in {
                _norm(name) for name in profile_names
            }:
                found.append(child)
            found.extend(_profile_nodes(child, profile_names))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, dict) and _norm(child.get("profile", "")) in {
                _norm(name) for name in profile_names
            }:
                found.append(child)
            found.extend(_profile_nodes(child, profile_names))
    return found


def _find_numeric(value: Any, aliases: set[str]) -> float | None:
    normalized_aliases = {_norm(alias) for alias in aliases}
    if isinstance(value, dict):
        for key, child in value.items():
            if _norm(key) in normalized_aliases and isinstance(child, (int, float)):
                return float(child)
        for child in value.values():
            found = _find_numeric(child, aliases)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_numeric(child, aliases)
            if found is not None:
                return found
    return None


def _find_profile_metric(artifacts, profiles: set[str], aliases: set[str]) -> float | None:
    for _, artifact in artifacts:
        for node in _profile_nodes(artifact, profiles):
            result = _find_numeric(node, aliases)
            if result is not None:
                return result
    # Some outputs already expose normalized top-level field names.
    for _, artifact in artifacts:
        result = _find_numeric(artifact, aliases)
        if result is not None:
            return result
    return None


def _scale_monthly(scale_path: Path, profile: str, volume: int) -> tuple[float | None, float | None]:
    if not scale_path.exists():
        return None, None
    try:
        data = json.loads(scale_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    row = next(
        (item for item in data.get("scenarios", {}).get(profile, {}).get("volumes", [])
         if int(item.get("monthly_conversations", -1)) == volume),
        None,
    )
    if row is None:
        return None, None
    inr = row.get("monthly_cost_inr")
    usd = row.get("monthly_cost_usd")
    return (
        float(inr) if isinstance(inr, (int, float)) else None,
        float(usd) if isinstance(usd, (int, float)) else None,
    )


def _claim_status(measured, expected, *, tolerance: float = 0.0, minimum=False):
    if measured is None:
        return "TBD"
    if minimum:
        return "CONFIRMED" if measured >= expected else "DIVERGES"
    return "CONFIRMED" if abs(measured - expected) <= tolerance else "DIVERGES"


def _interval_claim_status(interval, expected, *, tolerance: float = 0.0, minimum=False):
    if not isinstance(interval, dict):
        return "TBD"
    low, high = interval.get("low"), interval.get("high")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return "TBD"
    if minimum:
        if low >= expected:
            return "CONFIRMED"
        if high < expected:
            return "DIVERGES"
        return "TBD (interval overlaps threshold)"
    if low >= expected - tolerance and high <= expected + tolerance:
        return "CONFIRMED"
    if high < expected - tolerance or low > expected + tolerance:
        return "DIVERGES"
    return "TBD (interval overlaps tolerance boundary)"


def _summary_profile(out_dir: Path, profile: str) -> dict[str, Any]:
    path = out_dir / "eval_summary.json"
    if path.exists():
        try:
            return (json.loads(path.read_text(encoding="utf-8")).get("profiles") or {}).get(profile, {})
        except (OSError, json.JSONDecodeError):
            pass
    grid_path = out_dir / "p6" / "grid_summary.json"
    if not grid_path.exists():
        return {}
    try:
        grid = json.loads(grid_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (
        grid.get("split") != "test"
        or grid.get("mode") not in {"live", "replay"}
        or not grid.get("product_reportable")
    ):
        return {}
    return next(
        (point for point in grid.get("points", []) if point.get("profile") == profile),
        {},
    )


def _interval_cost_text(inr, usd, ci_inr, ci_usd) -> str:
    if not isinstance(inr, (int, float)) or not isinstance(usd, (int, float)):
        return "TBD"
    if not isinstance(ci_inr, dict) or not isinstance(ci_usd, dict):
        return "TBD (95% interval unavailable)"
    return (
        f"{fmt_money(inr, usd)} (95% bootstrap CI "
        f"{fmt_money(ci_inr['low'], ci_usd['low'])}–"
        f"{fmt_money(ci_inr['high'], ci_usd['high'])})"
    )


def _interval_percent_text(value, interval) -> str:
    if not isinstance(value, (int, float)) or not isinstance(interval, dict):
        return "TBD"
    return f"{value:.1f}% (95% CI {interval['low'] * 100:.1f}–{interval['high'] * 100:.1f}%)"


def _percent_interval(interval):
    if not isinstance(interval, dict):
        return None
    return {
        "low": float(interval["low"]) * 100,
        "high": float(interval["high"]) * 100,
    }


def _replacement(name: str, measured: dict[str, Any], sentence: str) -> str:
    if name == "baseline_cost" and measured.get("inr") is not None:
        return f"Baseline mean evaluated-conversation cost is {_interval_cost_text(measured['inr'], measured.get('usd'), measured.get('ci_inr'), measured.get('ci_usd'))}."
    if name == "optimized_cost" and measured.get("inr") is not None:
        return f"Optimized mean evaluated-conversation cost is {_interval_cost_text(measured['inr'], measured.get('usd'), measured.get('ci_inr'), measured.get('ci_usd'))}."
    if name == "cost_savings" and measured.get("percent") is not None:
        return f"ParchiAi reduces cost per five-turn conversation by {measured['percent']:.1f}%."
    if name == "monthly_cost" and measured.get("inr") is not None:
        return f"At 10,000 conversations a month, baseline cost is {fmt_money(measured['inr'], measured.get('usd'))}."
    if name == "cache_hit_rate" and measured.get("percent") is not None:
        return (
            "Semantic cache hit rate is "
            f"{_interval_percent_text(measured['percent'], measured.get('ci'))} "
            "on measured paraphrase pairs."
        )
    if name == "small_model_handle_rate" and measured.get("percent") is not None:
        return (
            "The small model handles "
            f"{_interval_percent_text(measured['percent'], measured.get('ci'))} "
            "of questions without escalation."
        )
    if name == "optimized_accuracy" and measured.get("percent") is not None:
        return f"Optimized answer accuracy is {_interval_percent_text(measured['percent'], measured.get('ci'))}."
    if name == "evaluation_size" and measured.get("count") is not None:
        if not measured.get("frozen"):
            return (
                f"The authored set contains {measured['count']} questions but is not frozen; "
                "accuracy claims remain TBD."
            )
        return f"Results use a frozen set of {measured['count']} evaluation questions."
    return f"Measurement is TBD; do not present this claim as confirmed: {sentence}"


def reconcile(
    claims_path: Path = DEFAULT_CLAIMS,
    out_dir: Path = ROOT / "out",
    pricing_path: Path = PRICING_PATH,
) -> str:
    claims = yaml.safe_load(claims_path.read_text(encoding="utf-8"))["claims"]
    pricing = load_pricing(pricing_path, enforce=False)
    pricing_reportable = not bool(pricing.get("_placeholder_pricing") or pricing.get("test_only"))
    artifacts = _read_json_artifacts(out_dir)
    issues: list[str] = []
    baseline_summary = _summary_profile(out_dir, "baseline_mid")
    optimized_summary = _summary_profile(out_dir, "optimized")

    baseline_inr = baseline_summary.get("mean_cost_inr_per_conversation")
    baseline_usd = baseline_summary.get("mean_cost_usd_per_conversation")
    baseline_ci_inr = baseline_summary.get("mean_cost_inr_ci95")
    baseline_ci_usd = baseline_summary.get("mean_cost_usd_ci95")
    optimized_inr = optimized_summary.get("mean_cost_inr_per_conversation")
    optimized_usd = optimized_summary.get("mean_cost_usd_per_conversation")
    optimized_ci_inr = optimized_summary.get("mean_cost_inr_ci95")
    optimized_ci_usd = optimized_summary.get("mean_cost_usd_ci95")
    if not isinstance(baseline_ci_inr, dict) or not isinstance(baseline_ci_usd, dict):
        baseline_inr = baseline_usd = None
    if not isinstance(optimized_ci_inr, dict) or not isinstance(optimized_ci_usd, dict):
        optimized_inr = optimized_usd = None
    if not pricing_reportable:
        baseline_inr = baseline_usd = optimized_inr = optimized_usd = None

    # The legacy percentage is not reported unless a paired relative interval is
    # available. The paired absolute delta is in eval_summary; do not reconstruct
    # a baseline comparison from independent profile means.
    savings = None

    cache_rate = optimized_summary.get("cache_hit_rate_paraphrase_percent")
    cache_ci = optimized_summary.get("cache_hit_rate_paraphrase_ci95")
    small_rate = optimized_summary.get("small_model_handle_rate_percent")
    small_ci = optimized_summary.get("small_model_handle_rate_ci95")
    accuracy = (
        optimized_summary.get("accuracy") * 100
        if isinstance(optimized_summary.get("accuracy"), (int, float)) else None
    )
    accuracy_ci = optimized_summary.get("accuracy_ci95")
    if not isinstance(accuracy_ci, dict):
        accuracy = None

    eval_path = ROOT / "data" / "eval" / "questions.jsonl"
    question_count = None
    eval_frozen = (ROOT / "data" / "eval" / "FROZEN.sha256").exists()
    if eval_path.exists():
        question_count = sum(bool(line.strip()) for line in eval_path.read_text(encoding="utf-8").splitlines())

    monthly_inr, monthly_usd = _scale_monthly(out_dir / "scale_model.json", "baseline", 10000)
    if not pricing_reportable:
        monthly_inr = monthly_usd = None

    observed = {
        "baseline_cost": {
            "inr": baseline_inr, "usd": baseline_usd,
            "ci_inr": baseline_ci_inr, "ci_usd": baseline_ci_usd,
        },
        "optimized_cost": {
            "inr": optimized_inr, "usd": optimized_usd,
            "ci_inr": optimized_ci_inr, "ci_usd": optimized_ci_usd,
        },
        "cost_savings": {"percent": savings},
        "monthly_cost": {"inr": monthly_inr, "usd": monthly_usd},
        "cache_hit_rate": {"percent": cache_rate, "ci": _percent_interval(cache_ci)},
        "small_model_handle_rate": {"percent": small_rate, "ci": _percent_interval(small_ci)},
        "optimized_accuracy": {"percent": accuracy, "ci": _percent_interval(accuracy_ci)},
        "evaluation_size": {"count": question_count, "frozen": eval_frozen},
    }

    lines = [
        "# Round 1 deck-claim reconciliation",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Pricing reportable: {'yes' if pricing_reportable else 'no — PLACEHOLDER PRICING — NOT REPORTABLE'}",
        "Missing measurements remain TBD; no deck claims are promoted from expected values.",
        "",
    ]
    for name, claim in claims.items():
        measured = observed.get(name, {})
        sentence = str(claim["sentence"])
        if name in {"baseline_cost", "optimized_cost", "monthly_cost"}:
            expected = {"inr": claim.get("expected_inr"), "usd": claim.get("expected_usd")}
            actual = measured.get("inr")
            tolerance = 0.01
            if name == "monthly_cost":
                status = _claim_status(actual, expected["inr"], tolerance=tolerance)
            else:
                status = _interval_claim_status(
                    measured.get("ci_inr"), expected["inr"], tolerance=tolerance
                )
            expected_text = fmt_money(expected["inr"], expected["usd"])
            actual_text = (
                _interval_cost_text(
                    actual, measured.get("usd"),
                    measured.get("ci_inr"), measured.get("ci_usd"),
                )
                if actual is not None and name != "monthly_cost"
                else (
                    fmt_money(actual, measured.get("usd"))
                    if actual is not None else "TBD"
                )
            )
        elif name in {"cost_savings", "cache_hit_rate", "small_model_handle_rate"}:
            expected_value = float(claim["expected_percent"])
            actual = measured.get("percent")
            if name == "cost_savings":
                status = "TBD (paired relative confidence interval unavailable)"
            else:
                status = _interval_claim_status(
                    measured.get("ci"), expected_value, tolerance=0.1
                )
            expected_text = f"{expected_value:.1f}%"
            actual_text = (
                _interval_percent_text(actual, measured.get("ci"))
                if actual is not None else "TBD"
            )
        elif name == "optimized_accuracy":
            expected_value = float(claim["minimum_percent"])
            actual = measured.get("percent")
            status = _interval_claim_status(
                measured.get("ci"), expected_value, minimum=True
            )
            expected_text = f"at least {expected_value:.1f}%"
            actual_text = (
                _interval_percent_text(actual, measured.get("ci"))
                if actual is not None else "TBD"
            )
        elif name == "evaluation_size":
            expected_value = int(claim["expected_count"])
            actual = measured.get("count")
            if actual is None:
                status = "TBD"
                actual_text = "TBD (eval file missing)"
            elif not measured.get("frozen"):
                status = "DIVERGES"
                actual_text = f"{actual} authored; not frozen"
            else:
                status = _claim_status(actual, expected_value)
                actual_text = str(actual)
            expected_text = f"{expected_value} frozen questions"
        else:
            expected_text = "TBD"
            actual_text = "TBD"
            status = "TBD"
        lines.extend([
            f"## {name}: {status}",
            f"- Deck claim: {sentence}",
            f"- Expected: {expected_text}",
            f"- Measured: {actual_text}",
        ])
        if status.startswith("DIVERGES"):
            replacement = _replacement(name, measured, sentence)
            lines.append(f"- Exact replacement sentence: {replacement}")
            issues.append(name)
        elif status.startswith("TBD"):
            lines.append(f"- Exact current deck sentence: {sentence}")
            lines.append(
                '- Safe replacement: "No verified measurement is available for this claim; '
                'do not present it as a result."'
            )
        else:
            lines.append("- No sentence change required.")
        lines.append("")
    lines.append(
        "A CONFIRMED result means the corresponding measured artifact matched; "
        "TBD is not confirmation."
    )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out")
    parser.add_argument("--pricing", type=Path, default=PRICING_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        report = reconcile(args.claims, args.out_dir, args.pricing)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f"Deck reconciliation failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    for line in report.splitlines():
        if line.startswith("## "):
            print(line[3:])
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
