"""OWNER: B — render evidence-only cost/quality report and generated write-up."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import PLACEHOLDER_NOTICE, load_pricing
from ParchiAi.stats import (
    bootstrap_mean_interval,
    mcnemar_exact,
    paired_bootstrap_difference,
    wilson_interval,
)
from ParchiAi.types import STAGES, fmt_money

OUT_DIR = ROOT / "out"
STAGE_WHY = {
    "embed_query": "Computes a query vector for retrieval and semantic matching.",
    "cache_lookup": "Checks for a safe, same-scope reusable fact answer.",
    "rewrite": "Makes elliptical follow-ups explicit using stored entity slots.",
    "retrieve": "Finds policy passages for the answer.",
    "rerank": "Moves the most relevant retrieved passages to the top.",
    "context_compress": "Builds bounded context and periodically refreshes memory.",
    "generate": "Produces the policy-grounded response.",
    "verify": "Checks factual claims and citations against the evidence.",
    "infra_alloc": "Allocates measured host cost to this conversation.",
    "ingestion_alloc": "Amortizes policy-ingestion cost across assumed corpus use.",
}


def _json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _eval_frozen(root: Path = ROOT, *, version: str = "v1") -> bool:
    if version == "v2":
        frozen_path = root / "data" / "eval" / "FROZEN_v2.sha256"
        eval_path = root / "data" / "eval" / "questions_v2.jsonl"
    else:
        frozen_path = root / "data" / "eval" / "FROZEN.sha256"
        eval_path = root / "data" / "eval" / "questions.jsonl"
    if not frozen_path.exists() or not eval_path.exists():
        return False
    expected = None
    for line in frozen_path.read_text(encoding="utf-8").splitlines():
        value = line.strip().split()
        if value and len(value[0]) == 64:
            expected = value[0].casefold()
            break
    return expected == hashlib.sha256(eval_path.read_bytes()).hexdigest()


def _percent(value) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) else "TBD"


def _proportion_display(successes: int, total: int) -> str:
    if total <= 0:
        return "TBD"
    point = successes / total
    interval = wilson_interval(successes, total)
    return (
        f"{point:.1%} (95% Wilson CI {interval[0]:.1%}–{interval[1]:.1%})"
        if interval else "TBD"
    )


def _mean_cost_display(
    values_inr: list[float],
    values_usd: list[float],
    *,
    scale: float = 1.0,
) -> str:
    if not values_inr or len(values_inr) != len(values_usd):
        return "TBD"
    mean_inr = sum(values_inr) / len(values_inr) * scale
    mean_usd = sum(values_usd) / len(values_usd) * scale
    ci_inr = bootstrap_mean_interval(values_inr)
    ci_usd = bootstrap_mean_interval(values_usd)
    if ci_inr is None or ci_usd is None:
        return "TBD"
    return (
        f"{fmt_money(mean_inr, mean_usd)} "
        f"(95% bootstrap CI {fmt_money(ci_inr[0] * scale, ci_usd[0] * scale)}–"
        f"{fmt_money(ci_inr[1] * scale, ci_usd[1] * scale)})"
    )


def _difference_cost_display(inr_result, usd_result, *, n: int | None = None) -> str:
    if not inr_result or not usd_result:
        return "TBD"
    mean_inr, interval_inr = inr_result
    mean_usd, interval_usd = usd_result
    return (
        f"{fmt_money(mean_inr, mean_usd)} "
        f"(95% paired bootstrap CI "
        f"{fmt_money(interval_inr[0], interval_usd[0])}–"
        f"{fmt_money(interval_inr[1], interval_usd[1])})"
        + (f"; n={n}" if n is not None else "")
    )


def _accuracy_difference_display(result, mcnemar_p: float | None, n: int) -> str:
    if not result:
        return "TBD (paired question set unavailable)"
    difference, interval = result
    return (
        f"{difference * 100:+.1f} pp "
        f"(95% paired bootstrap CI {interval[0] * 100:+.1f} to "
        f"{interval[1] * 100:+.1f} pp; exact McNemar p={mcnemar_p:.4g}; n={n})"
        if mcnemar_p is not None else "TBD"
    )


def _cost_display(inr, usd) -> str:
    if isinstance(inr, (int, float)) and isinstance(usd, (int, float)):
        return fmt_money(float(inr), float(usd))
    return "TBD"


def _profile_model(pricing, profile: str) -> str:
    models = pricing.get("models", {})
    entry = models.get(profile, {}) if isinstance(models, dict) else {}
    visited: set[str] = set()
    key = profile
    while isinstance(entry, dict) and entry.get("ref"):
        if key in visited:
            return "TBD (cyclic model reference)"
        visited.add(key)
        key = str(entry["ref"])
        entry = models.get(key, {})
    if not isinstance(entry, dict):
        return "TBD"
    provider = entry.get("provider")
    model = entry.get("model")
    if provider in (None, "", "TBD") or model in (None, "", "TBD"):
        return "TBD"
    return f"{provider}/{model}"


def _mean_conversation_cost(run, currency: str) -> float | None:
    if not run or not run.get("pricing_reportable"):
        return None
    items = run.get("items") or []
    values = [item.get(f"total_cost_{currency}") for item in items]
    if not values or any(not isinstance(value, (int, float)) for value in values):
        return None
    return sum(float(value) for value in values) / len(values)


def _paired_items(run_a, run_b):
    if not run_a or not run_b:
        return None
    items_a = {item.get("id"): item for item in run_a.get("items", [])}
    items_b = {item.get("id"): item for item in run_b.get("items", [])}
    if not items_a or set(items_a) != set(items_b):
        return None
    return [(items_a[qid], items_b[qid]) for qid in sorted(items_a)]


def _accuracy_summary(run, *, field: str = "correct") -> str:
    if not _accuracy_reportable(run):
        return "TBD"
    items = run.get("items", [])
    outcomes = [
        bool(item.get("deterministic", {}).get(
            "grounded" if field == "grounded" else "correct"
        ))
        for item in items
    ]
    return _proportion_display(sum(outcomes), len(outcomes))


def _five_turn_cost_samples(
    out_dir: Path, profile: str, *, pricing_reportable: bool
) -> tuple[list[float], list[float]]:
    ledger = out_dir / "ledger.sqlite"
    if not pricing_reportable or not ledger.exists():
        return [], []
    try:
        with closing(sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)) as connection:
            rows = connection.execute(
                """SELECT session_id, SUM(cost_inr), SUM(cost_usd)
                   FROM ledger
                   WHERE profile=? AND shadow=0 AND stage <> 'turn_summary'
                   GROUP BY session_id
                   HAVING COUNT(DISTINCT turn_index)=5""",
                (profile,),
            ).fetchall()
    except sqlite3.Error:
        return [], []
    return [float(row[1] or 0) for row in rows], [float(row[2] or 0) for row in rows]


def _five_turn_cost(
    out_dir: Path, profile: str, *, pricing_reportable: bool
) -> tuple[float | None, float | None]:
    ledger = out_dir / "ledger.sqlite"
    if not pricing_reportable or not ledger.exists():
        return None, None
    try:
        with closing(sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)) as connection:
            rows = connection.execute(
                """SELECT session_id, COUNT(DISTINCT turn_index),
                          SUM(cost_inr), SUM(cost_usd)
                   FROM ledger
                   WHERE profile=? AND shadow=0 AND stage <> 'turn_summary'
                   GROUP BY session_id
                   HAVING COUNT(DISTINCT turn_index)=5""",
                (profile,),
            ).fetchall()
    except sqlite3.Error:
        return None, None
    if not rows:
        return None, None
    return (
        sum(float(row[2] or 0) for row in rows) / len(rows),
        sum(float(row[3] or 0) for row in rows) / len(rows),
    )


def _accuracy_reportable(run) -> bool:
    return bool(
        run
        and run.get("eval_frozen")
        and run.get("llm_mode") in {"live", "replay"}
    )


def _type_rate(run, kind: str, key: str) -> str:
    if not _accuracy_reportable(run):
        return "TBD"
    stats = ((run.get("aggregate") or {}).get("by_type") or {}).get(kind)
    if not stats or not stats.get("count"):
        return "TBD"
    numerator = stats.get(key)
    return _proportion_display(int(numerator), int(stats["count"]))


def _stage_rows(run) -> list[str]:
    rows = []
    for stage in STAGES:
        sample_inr: list[float] = []
        sample_usd: list[float] = []
        if run and run.get("pricing_reportable"):
            for item in run.get("items", []):
                matching = [
                    row for row in item.get("stage_costs", [])
                    if row.get("stage") == stage
                    and isinstance(row.get("cost_inr"), (int, float))
                    and isinstance(row.get("cost_usd"), (int, float))
                ]
                if matching:
                    sample_inr.append(sum(float(row["cost_inr"]) for row in matching))
                    sample_usd.append(sum(float(row["cost_usd"]) for row in matching))
        display = _mean_cost_display(sample_inr, sample_usd)
        rows.append(
            f"| {stage} | {display} | {STAGE_WHY.get(stage, 'Policy pipeline stage.')} |"
        )
    return rows


def _stage_estimated_fraction(run) -> str:
    if not _accuracy_reportable(run):
        return "TBD (no frozen live/replay run)"
    tokens = estimated = 0
    for item in (run or {}).get("items", []):
        for stage in item.get("stage_costs", []):
            count = int(stage.get("input_tokens", 0) or 0) + int(stage.get("output_tokens", 0) or 0)
            tokens += count
            if stage.get("token_source") == "estimated":
                estimated += count
    return f"{estimated / tokens:.1%}" if tokens else "TBD"


def _format_output_value(key: str, value: Any, source: dict[str, Any], fx) -> str:
    if key.endswith("_inr"):
        usd_key = key[:-4] + "_usd"
        usd = source.get(usd_key)
        if isinstance(value, (int, float)) and isinstance(usd, (int, float)):
            return fmt_money(float(value), float(usd))
        return "TBD"
    if key.endswith("_usd"):
        inr_key = key[:-4] + "_inr"
        inr = source.get(inr_key)
        if isinstance(value, (int, float)) and isinstance(inr, (int, float)):
            return fmt_money(float(inr), float(value))
        if isinstance(value, (int, float)) and isinstance(fx, (int, float)):
            return fmt_money(float(value) * float(fx), float(value))
        return "TBD"
    return str(value)


def _infra_text(pricing: dict[str, Any]) -> str:
    infra = _json(OUT_DIR / "infra_measured.json")
    if not infra:
        return "TBD — `out/infra_measured.json` is absent."
    fields = []
    fx = pricing.get("usd_to_inr")
    for key in ("host_hourly_usd", "measured_queries_per_hour", "wall_seconds",
                "throughput_qph", "ingestion_usd_total"):
        if key in infra:
            fields.append(
                f"{key}={_format_output_value(key, infra[key], infra, fx)}"
            )
    return "; ".join(fields) or "TBD — no recognized measurements in the file."


def _scale_text(pricing: dict[str, Any]) -> str:
    scale = _json(OUT_DIR / "scale_model.json")
    if not scale:
        return "MODELLED — TBD (`out/scale_model.json` is absent)."
    parts = []
    for profile, scenario in (scale.get("scenarios") or {}).items():
        for row in scenario.get("volumes", []):
            inr = row.get("cost_per_conversation_inr")
            usd = row.get("cost_per_conversation_usd")
            ci_inr = row.get("cost_per_conversation_inr_ci95")
            ci_usd = row.get("cost_per_conversation_usd_ci95")
            if (
                isinstance(inr, (int, float)) and isinstance(usd, (int, float))
                and isinstance(ci_inr, dict) and isinstance(ci_usd, dict)
            ):
                display = (
                    f"{fmt_money(inr, usd)} (95% bootstrap CI "
                    f"{fmt_money(ci_inr['low'], ci_usd['low'])}–"
                    f"{fmt_money(ci_inr['high'], ci_usd['high'])})"
                )
            else:
                display = "TBD"
            parts.append(
                f"{profile}/{row.get('monthly_conversations', 'TBD')} "
                f"conversations={display}"
            )
    return "MODELLED — " + ("; ".join(parts) if parts else "per-conversation costs TBD.")


def build_report(out_dir: Path = OUT_DIR, root: Path = ROOT) -> tuple[str, str]:
    global OUT_DIR
    original_out_dir = OUT_DIR
    OUT_DIR = out_dir
    try:
        pricing = load_pricing(root / "config" / "pricing.yaml", enforce=False)
        runs = {
            name: _json(out_dir / f"eval_{name}.json")
            for name in ("baseline_mid", "baseline_frontier", "optimized")
        }
        optimized = runs["optimized"]
        eval_version = (
            "v2" if str((optimized or {}).get("eval_file", "")).endswith("questions_v2.jsonl")
            else "v1"
        )
        ablation = _json(out_dir / "ablation.json")
        curve = _json(out_dir / "cache_curve.json")
        reportable_costs = all(
            run and run.get("pricing_reportable")
            for run in runs.values()
        )
        accuracy_ready = all(_accuracy_reportable(run) for run in runs.values())

        five_turn_samples = {
            profile: _five_turn_cost_samples(
                out_dir, profile, pricing_reportable=reportable_costs
            )
            for profile in ("baseline_mid", "baseline_frontier", "optimized")
        }
        five_turn_costs = {
            profile: (
                sum(values[0]) / len(values[0]) if values[0] else None,
                sum(values[1]) / len(values[1]) if values[1] else None,
            )
            for profile, values in five_turn_samples.items()
        }
        optimized5_inr, optimized5_usd = five_turn_costs["optimized"]
        opt_five_inr, opt_five_usd = five_turn_samples["optimized"]
        ten_k_text = _mean_cost_display(opt_five_inr, opt_five_usd, scale=10000)

        paired_profiles = _paired_items(runs["baseline_mid"], optimized)
        paired_frontier_profiles = _paired_items(runs["baseline_frontier"], optimized)
        paired_accuracy_result = None
        paired_accuracy_p = None
        paired_frontier_accuracy_result = None
        paired_frontier_accuracy_p = None
        paired_cost_inr_result = paired_cost_usd_result = None
        paired_frontier_cost_inr_result = paired_frontier_cost_usd_result = None
        if paired_profiles and _accuracy_reportable(runs["baseline_mid"]) and _accuracy_reportable(optimized):
            baseline_correct = [
                bool(a.get("deterministic", {}).get("correct")) for a, _ in paired_profiles
            ]
            optimized_correct = [
                bool(b.get("deterministic", {}).get("correct")) for _, b in paired_profiles
            ]
            paired_accuracy_result = paired_bootstrap_difference(
                baseline_correct, optimized_correct
            )
            paired_accuracy_p = mcnemar_exact(baseline_correct, optimized_correct)
        if paired_profiles and runs["baseline_mid"].get("pricing_reportable") and optimized.get("pricing_reportable"):
            try:
                base_inr = [float(a["total_cost_inr"]) for a, _ in paired_profiles]
                opt_inr = [float(b["total_cost_inr"]) for _, b in paired_profiles]
                base_usd = [float(a["total_cost_usd"]) for a, _ in paired_profiles]
                opt_usd = [float(b["total_cost_usd"]) for _, b in paired_profiles]
                # Positive is a saving: baseline minus optimized, paired by question ID.
                paired_cost_inr_result = paired_bootstrap_difference(opt_inr, base_inr)
                paired_cost_usd_result = paired_bootstrap_difference(opt_usd, base_usd)
            except (KeyError, TypeError, ValueError):
                paired_cost_inr_result = paired_cost_usd_result = None
        if (
            paired_frontier_profiles
            and _accuracy_reportable(runs["baseline_frontier"])
            and _accuracy_reportable(optimized)
        ):
            frontier_correct = [
                bool(a.get("deterministic", {}).get("correct"))
                for a, _ in paired_frontier_profiles
            ]
            optimized_frontier_correct = [
                bool(b.get("deterministic", {}).get("correct"))
                for _, b in paired_frontier_profiles
            ]
            paired_frontier_accuracy_result = paired_bootstrap_difference(
                frontier_correct, optimized_frontier_correct
            )
            paired_frontier_accuracy_p = mcnemar_exact(
                frontier_correct, optimized_frontier_correct
            )
        if (
            paired_frontier_profiles
            and runs["baseline_frontier"].get("pricing_reportable")
            and optimized.get("pricing_reportable")
        ):
            try:
                frontier_inr = [float(a["total_cost_inr"]) for a, _ in paired_frontier_profiles]
                optimized_frontier_inr = [float(b["total_cost_inr"]) for _, b in paired_frontier_profiles]
                frontier_usd = [float(a["total_cost_usd"]) for a, _ in paired_frontier_profiles]
                optimized_frontier_usd = [float(b["total_cost_usd"]) for _, b in paired_frontier_profiles]
                paired_frontier_cost_inr_result = paired_bootstrap_difference(
                    optimized_frontier_inr, frontier_inr
                )
                paired_frontier_cost_usd_result = paired_bootstrap_difference(
                    optimized_frontier_usd, frontier_usd
                )
            except (KeyError, TypeError, ValueError):
                paired_frontier_cost_inr_result = paired_frontier_cost_usd_result = None
        cost_lines = []
        for name in ("baseline_mid", "baseline_frontier", "optimized"):
            run = runs[name]
            values_inr = [
                float(item["total_cost_inr"]) for item in (run or {}).get("items", [])
                if isinstance(item.get("total_cost_inr"), (int, float))
            ] if run and run.get("pricing_reportable") else []
            values_usd = [
                float(item["total_cost_usd"]) for item in (run or {}).get("items", [])
                if isinstance(item.get("total_cost_usd"), (int, float))
            ] if run and run.get("pricing_reportable") else []
            per_conversation = _mean_cost_display(values_inr, values_usd)
            five_inr, five_usd = five_turn_samples[name]
            cost_5turn_display = _mean_cost_display(five_inr, five_usd)
            model_name = (
                _profile_model(pricing, name)
                if name != "optimized"
                else _profile_model(pricing, "small")
            )
            cost_lines.append(
                f"| {name} | {model_name} | {cost_5turn_display} | "
                f"{_accuracy_summary(run)} |"
            )

        saving_text = _difference_cost_display(
            paired_cost_inr_result, paired_cost_usd_result,
            n=len(paired_profiles or []),
        )
        frontier_saving_text = _difference_cost_display(
            paired_frontier_cost_inr_result, paired_frontier_cost_usd_result,
            n=len(paired_frontier_profiles or []),
        )
        cost_5turn = _mean_cost_display(opt_five_inr, opt_five_usd)
        mean_lines = []
        for name in ("baseline_mid", "baseline_frontier", "optimized"):
            run = runs[name]
            vals_inr = [
                float(item["total_cost_inr"]) for item in (run or {}).get("items", [])
                if isinstance(item.get("total_cost_inr"), (int, float))
            ] if run and run.get("pricing_reportable") else []
            vals_usd = [
                float(item["total_cost_usd"]) for item in (run or {}).get("items", [])
                if isinstance(item.get("total_cost_usd"), (int, float))
            ] if run and run.get("pricing_reportable") else []
            mean_lines.append(
                f"| {name} | {_mean_cost_display(vals_inr, vals_usd)} |"
            )

        stage_rows = _stage_rows(optimized)
        ablation_rows = []
        for item in (ablation or {}).get("ablations", []):
            label = item.get("ablation", "TBD")
            ablated_run = _json(out_dir / f"eval_optimized_{label}.json")
            pairs = _paired_items(optimized, ablated_run)
            saving_inr = saving_usd = accuracy_delta = accuracy_p = None
            if pairs:
                try:
                    if optimized and optimized.get("pricing_reportable") and ablated_run.get("pricing_reportable"):
                        opt_i = [float(a["total_cost_inr"]) for a, _ in pairs]
                        abl_i = [float(b["total_cost_inr"]) for _, b in pairs]
                        opt_u = [float(a["total_cost_usd"]) for a, _ in pairs]
                        abl_u = [float(b["total_cost_usd"]) for _, b in pairs]
                        saving_inr = paired_bootstrap_difference(opt_i, abl_i)
                        saving_usd = paired_bootstrap_difference(opt_u, abl_u)
                    if _accuracy_reportable(optimized) and _accuracy_reportable(ablated_run):
                        opt_correct = [bool(a.get("deterministic", {}).get("correct")) for a, _ in pairs]
                        abl_correct = [bool(b.get("deterministic", {}).get("correct")) for _, b in pairs]
                        accuracy_delta = paired_bootstrap_difference(abl_correct, opt_correct)
                        accuracy_p = mcnemar_exact(abl_correct, opt_correct)
                except (KeyError, TypeError, ValueError):
                    pass
            saving_display = (
                _difference_cost_display(
                    saving_inr, saving_usd, n=len(pairs or [])
                )
                if saving_inr and saving_usd else "TBD"
            )
            accuracy_display = _accuracy_difference_display(
                accuracy_delta, accuracy_p, len(pairs or [])
            )
            ablation_rows.append(
                f"| {label} | {saving_display} | {accuracy_display} |"
            )
        if not ablation_rows:
            ablation_rows = [
                f"| {name} | TBD | TBD |"
                for name in (
                    "no_cache", "no_rerank", "no_router",
                    "no_compression", "full_history",
                )
            ]

        type_stats = (optimized or {}).get("aggregate", {}).get("by_type") or {}
        accuracy_rows = []
        for kind in (
            "single_turn", "multi_turn", "clarification",
            "out_of_policy", "paraphrase", "exception",
        ):
            stats = type_stats.get(kind, {})
            if not _accuracy_reportable(optimized):
                accuracy = "TBD"
            else:
                count = stats.get("count", 0)
                correct = stats.get("correct", 0)
                accuracy = _proportion_display(int(correct), int(count)) if count else "TBD"
            accuracy_rows.append(f"| {kind} | {accuracy} |")
        if not accuracy_rows:
            accuracy_rows = ["| TBD | TBD |"]

        route_rows = []
        route_stats = (optimized or {}).get("aggregate", {}).get("by_route") or {}
        for route_name in ("tier0", "llm"):
            stats = route_stats.get(route_name) or {}
            count = int(stats.get("count", 0) or 0)
            accuracy = (
                _proportion_display(int(stats.get("correct", 0)), count)
                if _accuracy_reportable(optimized) and count else "TBD"
            )
            route_rows.append(f"| {route_name} | {accuracy} | {count or '—'} |")

        cache_text = "TBD — no cache curve output."
        if curve:
            chosen = curve.get("chosen_threshold", "TBD")
            selected = next(
                (point for point in curve.get("points", [])
                 if point.get("threshold") == chosen),
                None,
            )
            if selected:
                cache_mode_note = (
                    "Test-only cache measurement (FakeLLM/hash embedding); "
                    if curve.get("llm_mode") == "fake" else ""
                )
                cache_text = (
                    f"{cache_mode_note}At threshold {chosen}, hit rate "
                    f"{_proportion_display(int(selected.get('hits', 0)), int(selected.get('paraphrase_pairs_evaluated', 0)))}, "
                    f"accuracy on hits "
                    f"{_proportion_display(int(selected.get('correct_hits', 0)), int(selected.get('hits', 0))) if selected.get('accuracy_on_hits') is not None else 'TBD'}. "
                    + curve.get("paraphrase_pair_caveat", "")
                )

        notice = (
            f"> **{PLACEHOLDER_NOTICE}.** Pricing is incomplete; product costs are TBD."
            if pricing.get("_placeholder_pricing") else ""
        )
        if not notice and any(
            run and run.get("llm_mode") == "fake" for run in runs.values()
        ):
            notice = "> **FakeLLM output is test-only.** It is not a product accuracy or cost result."
        groundedness = _accuracy_summary(optimized, field="grounded")
        refusal_correct = _type_rate(optimized, "out_of_policy", "refusal_correct")
        clarification_correct = _type_rate(
            optimized, "clarification", "clarification_correct"
        )
        if _accuracy_reportable(optimized):
            paraphrases = [
                item for item in optimized.get("items", [])
                if item.get("type") == "paraphrase"
            ]
            cache_rate_text = _proportion_display(
                sum(bool(item.get("cache_hit")) for item in paraphrases),
                len(paraphrases),
            )
            small_handled = [
                bool(item.get("small_model_handled"))
                for item in optimized.get("items", [])
            ]
            small_handle_text = _proportion_display(
                sum(small_handled), len(small_handled)
            )
        else:
            cache_rate_text = "TBD"
            small_handle_text = "TBD"
        paired_accuracy_text = _accuracy_difference_display(
            paired_accuracy_result,
            paired_accuracy_p,
            len(paired_profiles or []),
        )
        paired_frontier_accuracy_text = _accuracy_difference_display(
            paired_frontier_accuracy_result,
            paired_frontier_accuracy_p,
            len(paired_frontier_profiles or []),
        )
        test_run_count = 0
        test_log = out_dir / "test_split_runs.log"
        if test_log.exists():
            test_run_count = sum(
                1 for line in test_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        route_turns = (optimized or {}).get("aggregate", {}).get("route_turns") or {}
        tier0_turn_share = _proportion_display(
            int(route_turns.get("tier0", 0)),
            int(route_turns.get("total", 0)),
        )
        report = f"""# ParchiAi cost and quality report

{notice}

## Executive summary

| Profile | Model | Five-turn conversation cost | Accuracy (95% Wilson CI) |
|---|---|---:|---:|
{chr(10).join(cost_lines)}

- **Five-turn optimized conversation:** {cost_5turn}
- **Paired saving vs baseline_mid per evaluated conversation:** {saving_text}
- **Paired saving vs baseline_frontier per evaluated conversation:** {frontier_saving_text}
- **Optimized − baseline_mid accuracy:** {paired_accuracy_text}
- **Optimized − baseline_frontier accuracy:** {paired_frontier_accuracy_text}
- **Optimized cost per 10,000 five-turn conversations:** {ten_k_text}
- **Groundedness:** {groundedness}
- **Correct refusals (out-of-policy items):** {refusal_correct}
- **Correct clarifications:** {clarification_correct}
- **Cache hit rate (paraphrase pairs only):** {cache_rate_text}
- **Small-model handle rate:** {small_handle_text}
- **Estimated-token share:** {_stage_estimated_fraction(optimized)}
- **Held-out test runs logged:** {test_run_count}
- **Tier-0 share of user turns:** {tier0_turn_share}

Mean per-evaluation-question cost is not a measured five-turn conversation cost. The five-turn value remains TBD unless a reportable `out/ledger.sqlite` contains a conversation with exactly five turns for that profile.

### Mean cost per evaluated question (not the five-turn KPI)

| Profile | Mean cost per evaluated conversation |
|---|---:|
{chr(10).join(mean_lines)}

## Stage costs (optimized)

| Stage | Mean per-question cost (95% bootstrap CI) | Why it is present |
|---|---:|---|
{chr(10).join(stage_rows)}

## Ablation waterfall

| Ablation | Paired saving vs optimized (95% bootstrap CI) | Paired accuracy delta (95% CI; exact McNemar p) |
|---|---:|---:|
{chr(10).join(ablation_rows)}

## Accuracy by question type (optimized)

| Type | Accuracy (95% Wilson CI) |
|---|---:|
{chr(10).join(accuracy_rows)}

## Accuracy by final-answer route (optimized dev)

| Route | Accuracy (95% Wilson CI) | Questions |
|---|---:|---:|
{chr(10).join(route_rows)}

## Semantic cache curve

{cache_text}

The cache statistic is measured only on questions labelled `paraphrase`, not estimated general production traffic.

## How to read the intervals

A 95% Wilson interval gives a plausible range for the underlying accuracy (or proportion) given the observed correct/total count. A 95% bootstrap interval resamples whole evaluated conversations to show uncertainty in the mean cost. Baseline comparisons resample matched question IDs together, preserving the pairing; the exact McNemar p-value is a secondary check based only on questions where the two profiles disagree.

## Infrastructure, scale, and allocation assumptions

- Ingestion/host allocation inputs: {_infra_text(pricing)}
- Scale projection: {_scale_text(pricing)}
- Cost allocation: host hourly rate ÷ measured queries/hour; ingestion total ÷ assumed corpus lifetime; report only when both configured inputs are available.

## Model and evaluation provenance

- Baseline mid model: {_profile_model(pricing, 'baseline_mid')}
- Baseline frontier model: {_profile_model(pricing, 'baseline_frontier')}
- Human-recorded baseline model rationale: {pricing.get('baseline_model_rationale') or 'TBD'}
- Eval frozen ({eval_version}): {_eval_frozen(root, version=eval_version)}
- Accuracy is shown only for live/replay runs on the frozen set; FakeLLM runs remain test-only.
- Judge costs are kept separately in `out/judge_cost.json` and are never added to product ledger totals.

## Limitations

- Pricing, FX, and infrastructure inputs still TBD where configuration is incomplete.
- Retrieval and model quality are environment-dependent; do not transfer hash-embedding or FakeLLM measurements to live-model claims.
- Not counted unless present in the ledger: { _stage_estimated_fraction(optimized) } of recorded model tokens were estimated.
- At 10× volume, local compute/host throughput and cache hit rate must be remeasured; scale output is labelled MODELLED, not measured.
"""
        writeup = _make_writeup(
            reportable_costs=reportable_costs,
            accuracy_ready=accuracy_ready,
            saving_text=saving_text,
            cost_5turn=cost_5turn,
            ablation_rows=ablation_rows,
            pricing=pricing,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cost_report.md").write_text(report, encoding="utf-8")
        (root / "WRITEUP.md").write_text(writeup, encoding="utf-8")
        return report, writeup
    finally:
        OUT_DIR = original_out_dir


def _make_writeup(
    *,
    reportable_costs: bool,
    accuracy_ready: bool,
    saving_text: str,
    cost_5turn: str,
    ablation_rows: list[str],
    pricing: dict[str, Any],
) -> str:
    pricing_status = "reportable prices configured" if reportable_costs else "pricing TBD; no product cost claims"
    accuracy_status = "frozen live/replay accuracy available" if accuracy_ready else "accuracy TBD pending frozen live/replay evaluation"
    ablations = "\n".join(f"- {row.strip('| ')}" for row in ablation_rows)
    return f"""# ParchiAi write-up

This write-up is generated from `out/` evaluation and report artifacts. No result is hand-entered.

## Technique → mechanism → measured impact → accuracy cost

- **Semantic cache:** scoped by policy version, profile, grade, city tier, and intent; reuses only self-contained answers. Measured marginal ₹ impact: {saving_text}. Accuracy cost: shown by the cache curve only when a reportable frozen run exists; otherwise TBD.
- **Rewrite and memory:** rule-based entity carry-over plus bounded standalone-query rewrite. Five-turn cost: {cost_5turn}; accuracy cost: {accuracy_status}.
- **Reranking and compression:** select and bound evidence before generation. Marginal ablation evidence:
{ablations}

Current cost status: {pricing_status}. Baseline model rationale: {pricing.get('baseline_model_rationale') or 'TBD'}.
"""


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    report, _ = build_report(args.out_dir, args.root)
    print(f"Wrote {args.out_dir / 'cost_report.md'}")
    print("Cost and accuracy estimates include 95% intervals in the report.")
    print(f"Held-out test runs logged: {_test_run_count(args.out_dir / 'test_split_runs.log')}")
    if PLACEHOLDER_NOTICE in report:
        print(PLACEHOLDER_NOTICE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
