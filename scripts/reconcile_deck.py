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


def _replacement(name: str, measured: dict[str, Any], sentence: str) -> str:
    if name == "baseline_cost" and measured.get("inr") is not None:
        return f"Baseline costs {fmt_money(measured['inr'], measured.get('usd'))} per five-turn conversation."
    if name == "optimized_cost" and measured.get("inr") is not None:
        return f"Optimized costs {fmt_money(measured['inr'], measured.get('usd'))} per five-turn conversation."
    if name == "cost_savings" and measured.get("percent") is not None:
        return f"ParchiAi reduces cost per five-turn conversation by {measured['percent']:.1f}%."
    if name == "monthly_cost" and measured.get("inr") is not None:
        return f"At 10,000 conversations a month, baseline cost is {fmt_money(measured['inr'], measured.get('usd'))}."
    if name == "cache_hit_rate" and measured.get("percent") is not None:
        return f"Semantic cache hit rate is {measured['percent']:.1f}% on measured paraphrase pairs."
    if name == "small_model_handle_rate" and measured.get("percent") is not None:
        return f"The small model handles {measured['percent']:.1f}% of questions without escalation."
    if name == "optimized_accuracy" and measured.get("percent") is not None:
        return f"Optimized answer accuracy is {measured['percent']:.1f}%."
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

    baseline_inr = _find_profile_metric(
        artifacts, {"baseline_mid", "baseline"},
        METRIC_ALIASES["baseline_cost_inr_per_conversation"],
    )
    baseline_usd = _find_profile_metric(
        artifacts, {"baseline_mid", "baseline"},
        METRIC_ALIASES["baseline_cost_usd_per_conversation"],
    )
    optimized_inr = _find_profile_metric(
        artifacts, {"optimized"}, METRIC_ALIASES["optimized_cost_inr_per_conversation"]
    )
    optimized_usd = _find_profile_metric(
        artifacts, {"optimized"}, METRIC_ALIASES["optimized_cost_usd_per_conversation"]
    )
    if not pricing_reportable:
        baseline_inr = baseline_usd = optimized_inr = optimized_usd = None

    savings = None
    if baseline_inr and optimized_inr is not None and baseline_inr > 0:
        savings = (baseline_inr - optimized_inr) / baseline_inr * 100
    if savings is None:
        savings = _find_profile_metric(artifacts, {"optimized"}, METRIC_ALIASES["savings_percent"])
        if savings is not None and 0 <= savings <= 1:
            savings *= 100

    cache_rate = _find_profile_metric(
        artifacts, {"optimized"}, METRIC_ALIASES["paraphrase_cache_hit_rate_percent"]
    )
    if cache_rate is not None and 0 <= cache_rate <= 1:
        cache_rate *= 100
    small_rate = _find_profile_metric(
        artifacts, {"optimized"}, METRIC_ALIASES["small_model_handle_rate_percent"]
    )
    if small_rate is not None and 0 <= small_rate <= 1:
        small_rate *= 100
    accuracy = _find_profile_metric(
        artifacts, {"optimized"}, METRIC_ALIASES["optimized_accuracy_percent"]
    )
    if accuracy is not None and 0 <= accuracy <= 1:
        accuracy *= 100

    eval_path = ROOT / "data" / "eval" / "questions.jsonl"
    question_count = None
    eval_frozen = (ROOT / "data" / "eval" / "FROZEN.sha256").exists()
    if eval_path.exists():
        question_count = sum(bool(line.strip()) for line in eval_path.read_text(encoding="utf-8").splitlines())

    monthly_inr, monthly_usd = _scale_monthly(out_dir / "scale_model.json", "baseline", 10000)
    if not pricing_reportable:
        monthly_inr = monthly_usd = None

    observed = {
        "baseline_cost": {"inr": baseline_inr, "usd": baseline_usd},
        "optimized_cost": {"inr": optimized_inr, "usd": optimized_usd},
        "cost_savings": {"percent": savings},
        "monthly_cost": {"inr": monthly_inr, "usd": monthly_usd},
        "cache_hit_rate": {"percent": cache_rate},
        "small_model_handle_rate": {"percent": small_rate},
        "optimized_accuracy": {"percent": accuracy},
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
            status = _claim_status(actual, expected["inr"], tolerance=tolerance)
            expected_text = fmt_money(expected["inr"], expected["usd"])
            actual_text = (
                fmt_money(actual, measured.get("usd")) if actual is not None else "TBD"
            )
        elif name in {"cost_savings", "cache_hit_rate", "small_model_handle_rate"}:
            expected_value = float(claim["expected_percent"])
            actual = measured.get("percent")
            status = _claim_status(actual, expected_value, tolerance=0.1)
            expected_text = f"{expected_value:.1f}%"
            actual_text = f"{actual:.1f}%" if actual is not None else "TBD"
        elif name == "optimized_accuracy":
            expected_value = float(claim["minimum_percent"])
            actual = measured.get("percent")
            status = _claim_status(actual, expected_value, minimum=True)
            expected_text = f"at least {expected_value:.1f}%"
            actual_text = f"{actual:.1f}%" if actual is not None else "TBD"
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
        if status == "DIVERGES":
            replacement = _replacement(name, measured, sentence)
            lines.append(f"- Exact replacement sentence: {replacement}")
            issues.append(name)
        elif status == "TBD":
            lines.append(f"- Exact sentence remains unverified: {sentence}")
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
