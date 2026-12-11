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


def _eval_frozen(root: Path = ROOT) -> bool:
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
    return f"{int(numerator) / int(stats['count']):.1%}"


def _stage_rows(run) -> list[str]:
    rows = []
    totals = (run or {}).get("stage_totals") or {}
    for stage in STAGES:
        values = totals.get(stage) or {}
        inr, usd = values.get("cost_inr"), values.get("cost_usd")
        display = (
            _cost_display(inr, usd)
            if isinstance(inr, (int, float)) and isinstance(usd, (int, float))
            else "TBD"
        )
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
    fx = pricing.get("usd_to_inr")
    return "MODELLED — " + ", ".join(
        f"{key}={_format_output_value(key, value, scale, fx)}"
        for key, value in scale.items()
    )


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
        ablation = _json(out_dir / "ablation.json")
        curve = _json(out_dir / "cache_curve.json")
        reportable_costs = all(
            run and run.get("pricing_reportable")
            for run in runs.values()
        )
        accuracy_ready = all(_accuracy_reportable(run) for run in runs.values())

        five_turn_costs = {
            profile: _five_turn_cost(
                out_dir, profile, pricing_reportable=reportable_costs
            )
            for profile in ("baseline_mid", "baseline_frontier", "optimized")
        }
        mid5 = five_turn_costs["baseline_mid"][0]
        optimized5 = five_turn_costs["optimized"][0]
        if reportable_costs and mid5 is not None and optimized5 is not None and mid5 > 0:
            saved_pct = (mid5 - optimized5) / mid5 * 100
        else:
            saved_pct = None
        optimized5_inr, optimized5_usd = five_turn_costs["optimized"]
        ten_k_text = (
            fmt_money(optimized5_inr * 10000, optimized5_usd * 10000)
            if reportable_costs and optimized5_inr is not None and optimized5_usd is not None
            else "TBD"
        )
        cost_lines = []
        for name in ("baseline_mid", "baseline_frontier", "optimized"):
            run = runs[name]
            avg_inr = _mean_conversation_cost(run, "inr")
            avg_usd = _mean_conversation_cost(run, "usd")
            per_conversation = _cost_display(avg_inr, avg_usd)
            five_inr, five_usd = five_turn_costs[name]
            cost_5turn_display = (
                _cost_display(five_inr, five_usd)
                if reportable_costs and five_inr is not None and five_usd is not None
                else "TBD"
            )
            model_name = (
                _profile_model(pricing, name)
                if name != "optimized"
                else _profile_model(pricing, "small")
            )
            cost_lines.append(
                f"| {name} | {model_name} | {cost_5turn_display} | "
                f"{_percent((run or {}).get('aggregate', {}).get('accuracy')) if _accuracy_reportable(run) else 'TBD'} |"
            )

        saving_text = f"{saved_pct:.1f}%" if saved_pct is not None else "TBD"
        cost_5turn = (
            _cost_display(optimized5_inr, optimized5_usd)
            if reportable_costs and optimized5_inr is not None and optimized5_usd is not None
            else "TBD"
        )
        mean_lines = []
        for name in ("baseline_mid", "baseline_frontier", "optimized"):
            mean_lines.append(
                f"| {name} | {_cost_display(_mean_conversation_cost(runs[name], 'inr'), _mean_conversation_cost(runs[name], 'usd'))} |"
            )

        stage_rows = _stage_rows(optimized)
        ablation_rows = []
        for item in (ablation or {}).get("ablations", []):
            ablation_rows.append(
                f"| {item.get('ablation', 'TBD')} | "
                f"{item.get('marginal_saving_vs_optimized_display', 'TBD')} | "
                f"{item.get('accuracy_delta_display', 'TBD')} |"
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
                accuracy = f"{correct / count:.1%}" if count else "TBD"
            accuracy_rows.append(f"| {kind} | {accuracy} |")
        if not accuracy_rows:
            accuracy_rows = ["| TBD | TBD |"]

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
                    f"{cache_mode_note}At threshold {chosen}, hit rate {_percent(selected.get('hit_rate'))}, "
                    f"accuracy on hits {_percent(selected.get('accuracy_on_hits'))}. "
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
        groundedness = (
            _percent((optimized or {}).get("aggregate", {}).get("grounded"))
            if _accuracy_reportable(optimized) else "TBD"
        )
        refusal_correct = _type_rate(optimized, "out_of_policy", "refusal_correct")
        clarification_correct = _type_rate(
            optimized, "clarification", "clarification_correct"
        )
        if _accuracy_reportable(optimized):
            cache_rate_text = _percent(
                (optimized.get("aggregate") or {}).get(
                    "cache_hit_rate_paraphrase_percent"
                )
            )
            small_handle_text = _percent(
                (optimized.get("aggregate") or {}).get(
                    "small_model_handle_rate_percent"
                )
            )
        else:
            cache_rate_text = "TBD"
            small_handle_text = "TBD"
        report = f"""# ParchiAi cost and quality report

{notice}

## Executive summary

| Profile | Model | Measured five-turn cost | Accuracy |
|---|---|---:|---:|
{chr(10).join(cost_lines)}

- **Five-turn optimized conversation:** {cost_5turn}
- **Saving vs baseline_mid:** {saving_text}
- **Optimized cost per 10,000 five-turn conversations:** {ten_k_text}
- **Groundedness:** {groundedness}
- **Correct refusals (out-of-policy items):** {refusal_correct}
- **Correct clarifications:** {clarification_correct}
- **Cache hit rate (paraphrase pairs only):** {cache_rate_text}
- **Small-model handle rate:** {small_handle_text}
- **Estimated-token share:** {_stage_estimated_fraction(optimized)}

Mean per-evaluation-question cost is not a measured five-turn conversation cost. The five-turn value remains TBD unless a reportable `out/ledger.sqlite` contains a conversation with exactly five turns for that profile.

### Mean cost per evaluated question (not the five-turn KPI)

| Profile | Mean evaluated-question cost |
|---|---:|
{chr(10).join(mean_lines)}

## Stage costs (optimized)

| Stage | Mean cost | Why it is present |
|---|---:|---|
{chr(10).join(stage_rows)}

## Ablation waterfall

| Ablation | Marginal saving vs optimized | Accuracy delta |
|---|---:|---:|
{chr(10).join(ablation_rows)}

## Accuracy by question type (optimized)

| Type | Accuracy |
|---|---:|
{chr(10).join(accuracy_rows)}

## Semantic cache curve

{cache_text}

The cache statistic is measured only on questions labelled `paraphrase`, not estimated general production traffic.

## Infrastructure, scale, and allocation assumptions

- Ingestion/host allocation inputs: {_infra_text(pricing)}
- Scale projection: {_scale_text(pricing)}
- Cost allocation: host hourly rate ÷ measured queries/hour; ingestion total ÷ assumed corpus lifetime; report only when both configured inputs are available.

## Model and evaluation provenance

- Baseline mid model: {_profile_model(pricing, 'baseline_mid')}
- Baseline frontier model: {_profile_model(pricing, 'baseline_frontier')}
- Human-recorded baseline model rationale: {pricing.get('baseline_model_rationale') or 'TBD'}
- Eval frozen: {_eval_frozen(root)}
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
    eval_runs = {
        name: _json(args.out_dir / f"eval_{name}.json")
        for name in ("baseline_mid", "baseline_frontier", "optimized")
    }
    for name, run in eval_runs.items():
        mean_inr = _mean_conversation_cost(run, "inr")
        mean_usd = _mean_conversation_cost(run, "usd")
        if mean_inr is not None and mean_usd is not None:
            print(f"{name} mean per evaluated conversation: {fmt_money(mean_inr, mean_usd)}")
        else:
            print(f"{name} mean per evaluated conversation: TBD")
    base, optimized = eval_runs["baseline_mid"], eval_runs["optimized"]
    if _accuracy_reportable(base) and _accuracy_reportable(optimized):
        delta = (
            optimized["aggregate"]["accuracy"] - base["aggregate"]["accuracy"]
        ) * 100
        print(f"Accuracy delta (optimized − baseline_mid): {delta:+.1f} pp")
    else:
        print("Accuracy delta (optimized − baseline_mid): TBD")
    if PLACEHOLDER_NOTICE in report:
        print(PLACEHOLDER_NOTICE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
