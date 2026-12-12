"""Render the Prompt 6 report only from saved run artifacts."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "out"
GRID_PATH = OUT / "p6" / "grid_summary.json"
REPORT_PATH = OUT / "cost_report.md"
METADATA_PATH = OUT / "cost_report_metadata.json"

from ParchiAi.stats import bootstrap_mean_interval, wilson_interval


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _percent(value: Any, interval: Any = None) -> str:
    if not isinstance(value, (int, float)):
        return "TBD"
    if isinstance(interval, dict) and all(
        isinstance(interval.get(key), (int, float)) for key in ("low", "high")
    ):
        return (
            f"{float(value):.1%} "
            f"(95% Wilson CI {float(interval['low']):.1%}–{float(interval['high']):.1%})"
        )
    return f"{float(value):.1%} (95% interval unavailable)"


def _money_interval(value: Any, interval: Any, currency: str = "INR") -> str:
    if not isinstance(value, (int, float)):
        return "TBD"
    if not isinstance(interval, dict):
        return f"{currency} {float(value):.6f} (95% bootstrap CI unavailable)"
    low, high = interval.get("low"), interval.get("high")
    if not all(isinstance(item, (int, float)) for item in (low, high)):
        return f"{currency} {float(value):.6f} (95% bootstrap CI unavailable)"
    return (
        f"{currency} {float(value):.6f} "
        f"(95% bootstrap CI {float(low):.6f}–{float(high):.6f})"
    )


def _paired(point: dict[str, Any]) -> str:
    result = point.get("paired_accuracy_delta_vs_baseline_mid")
    if not isinstance(result, dict):
        return "TBD"
    ci = result.get("ci95") or {}
    difference = result.get("difference")
    if not isinstance(difference, (int, float)):
        return "TBD"
    if not all(isinstance(ci.get(key), (int, float)) for key in ("low", "high")):
        return f"{float(difference) * 100:+.1f} pp (95% paired CI unavailable)"
    return (
        f"{float(difference) * 100:+.1f} pp "
        f"(95% paired bootstrap CI {float(ci['low']) * 100:+.1f} to "
        f"{float(ci['high']) * 100:+.1f} pp; n={result.get('matched_questions', 0)})"
    )


def _test_run_records(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            records.append(row)
    return records


def _stage_table(out_dir: Path, optimized: dict[str, Any] | None) -> list[str]:
    if not optimized:
        return ["| — | TBD | no optimized dev artifact |"]
    ledger = out_dir / "p6" / "dev" / "optimized" / "ledger.sqlite"
    stage_costs: dict[str, list[float]] = {}
    if ledger.exists():
        import sqlite3

        try:
            with sqlite3.connect(ledger) as connection:
                rows = connection.execute(
                    """SELECT stage, session_id, SUM(cost_inr)
                       FROM ledger
                       WHERE shadow=0 AND stage <> 'turn_summary'
                       GROUP BY stage, session_id"""
                ).fetchall()
            for stage, _session, value in rows:
                stage_costs.setdefault(str(stage), []).append(float(value or 0.0))
        except sqlite3.Error:
            stage_costs = {}
    if not stage_costs:
        return ["| — | TBD | stage-cost samples unavailable |"]
    rendered = []
    for stage, values in sorted(stage_costs.items()):
        ci = bootstrap_mean_interval(values, seed=2026)
        interval = {"low": ci[0], "high": ci[1]} if ci else None
        rendered.append(
            f"| `{stage}` | {_money_interval(sum(values) / len(values), interval)} | "
            f"{len(values)} diagnostic conversations |"
        )
    return rendered


def _cost_attainment(
    out_dir: Path, test_runs: list[dict[str, Any]], budget: float
) -> str:
    samples = []
    for run in test_runs:
        path = out_dir / "p6" / "test" / str(run.get("profile", "")) / (
            f"eval_{run.get('profile', '')}.json"
        )
        report = _read_json(path)
        for item in (report or {}).get("items") or []:
            value = item.get("total_cost_inr")
            if isinstance(value, (int, float)):
                samples.append(float(value) <= budget)
    if not samples:
        return "TBD — no reportable held-out test conversations; 0 tested."
    successes = sum(samples)
    interval = wilson_interval(successes, len(samples))
    return (
        f"{successes}/{len(samples)} = {successes / len(samples):.1%} "
        f"(95% Wilson CI {interval[0]:.1%}–{interval[1]:.1%})"
    )


def build_report(out_dir: Path = OUT, root: Path = ROOT) -> tuple[str, dict[str, Any]]:
    grid = _read_json(out_dir / "p6" / "grid_summary.json")
    pricing = _read_json(root / "config" / "pricing.yaml")
    if pricing is None:
        import yaml

        pricing = yaml.safe_load((root / "config" / "pricing.yaml").read_text(encoding="utf-8")) or {}
    budget = float(pricing["cost_budget_inr"])
    points = (grid or {}).get("points") or []
    by_name = {point.get("profile"): point for point in points}
    baseline_mid = by_name.get("baseline_mid") or {}
    baseline_frontier = by_name.get("baseline_frontier") or {}
    optimized = by_name.get("optimized") or {}
    chosen_name = (grid or {}).get("selected_profile")
    chosen = by_name.get(chosen_name) if chosen_name else None
    records = _test_run_records(out_dir / "test_split_runs.log")
    security = (out_dir / "security_report.md")
    security_text = security.read_text(encoding="utf-8") if security.exists() else ""
    security_result = re.search(r"Result:\s+\*\*(\d+/\d+ passed)\*\*", security_text)
    demo_security = _read_json(out_dir / "p6" / "demo_security_checks.json") or {}
    demo_security_summary = (
        ", ".join(
            f"{name}={'PASS' if value else 'FAIL'}"
            for name, value in sorted(demo_security.items())
        )
        if demo_security else "offline Fake-stage demo checks unavailable"
    )
    policy_demo = out_dir / "p6" / "policy_update_demo.txt"
    policy_summary = (
        policy_demo.read_text(encoding="utf-8").strip()
        if policy_demo.exists() else
        "Not rerun for Prompt 6 yet; prior Prompt 5 demo is test-fixture-only."
    )
    demo_story = _read_json(out_dir / "p6" / "demo_session.json")
    story_cost = (demo_story or {}).get("scripted_five_turn_cost") or {}
    story_cost_inr = story_cost.get("cost_inr")
    if isinstance(story_cost_inr, (int, float)):
        story_cost_summary = (
            f"₹{float(story_cost_inr):.6f} "
            f"({'product-reportable' if story_cost.get('reportable') else 'test-only/non-reportable'})"
        )
    else:
        story_cost_summary = "TBD — demo prewarm/replay was not completed."
    infra = _read_json(out_dir / "p6" / "infra_measured.json") or {}
    infra_measurements = infra.get("measurements") or []
    if isinstance(infra_measurements, dict):
        infra_rows = [
            infra_measurements[key]
            for key in sorted(infra_measurements, key=lambda value: int(value))
        ]
    elif isinstance(infra_measurements, list):
        infra_rows = infra_measurements
    else:
        infra_rows = []
    infra_summary = (
        f"mode={infra.get('measurement_mode', 'unknown')}; "
        f"reportable={bool(infra.get('reportable'))}; "
        + "; ".join(
            f"c{row.get('concurrency')}: "
            f"{row.get('successful_queries')}/{row.get('requested_queries')} success, "
            f"{float(row.get('queries_per_hour')):.0f} qph, "
            f"p95={float(row.get('p95_latency_ms')):.0f} ms"
            for row in infra_rows
            if isinstance(row.get("queries_per_hour"), (int, float))
            and isinstance(row.get("p95_latency_ms"), (int, float))
        )
        if infra else "Not run for Prompt 6."
    )
    scale = _read_json(out_dir / "p6" / "scale_model.json") or {}
    scale_summary = (
        f"{scale.get('status', 'status unavailable')}; "
        f"reportable={bool(scale.get('reportable'))}; "
        f"profiles={', '.join(sorted((scale.get('scenarios') or {}).keys())) or 'none'}"
        if scale else "Not run for Prompt 6."
    )
    failure_path = out_dir / "p6" / "failure_analysis_test.md"
    failure_dev_path = out_dir / "p6" / "failure_analysis_dev.md"
    if failure_path.exists():
        failure_text = failure_path.read_text(encoding="utf-8").strip()
    elif failure_dev_path.exists():
        failure_text = (
            "Test-split failure analysis unavailable because the v2 test set is not ready. "
            "Supplemental FakeLLM dev diagnostic (not test evidence):\n\n"
            + failure_dev_path.read_text(encoding="utf-8").strip()
        )
    else:
        failure_text = (
            "Test-split failure analysis unavailable: the v2 test set is not ready; "
            "no test failure analysis was run."
        )

    points_rows = []
    for point in points:
        status = point.get("status", "unknown")
        if status != "complete":
            points_rows.append(
                f"| `{point.get('profile')}` | {status} | TBD | TBD | TBD |"
            )
            continue
        points_rows.append(
            f"| `{point['profile']}` | {point.get('mode')} diagnostic | "
            f"{_percent(point.get('accuracy'), point.get('accuracy_ci95'))} | "
            f"{_money_interval(point.get('mean_cost_inr_per_dev_conversation'), point.get('mean_cost_inr_ci95'))} | "
            f"{_paired(point)} |"
        )

    mean_cost_status = (
        "Product mean costs are not reportable: this grid used FakeLLM and "
        "test-only fixture tariffs."
        if grid and not grid.get("product_reportable")
        else "Product costs are computed from the complete product ledger."
    )
    product_accuracy_status = (
        "No product configuration selected. The available runs are diagnostics, "
        "not live/replay selection evidence."
        if not chosen
        else f"Selected `{chosen_name}`: {grid.get('selection_reason', '')}"
    )
    if baseline_mid:
        baseline_summary = (
            f"`baseline_mid`: {_percent(baseline_mid.get('accuracy'), baseline_mid.get('accuracy_ci95'))}; "
            f"diagnostic cost {_money_interval(baseline_mid.get('mean_cost_inr_per_dev_conversation'), baseline_mid.get('mean_cost_inr_ci95'))}."
        )
    else:
        baseline_summary = "`baseline_mid`: no completed dev artifact."
    if baseline_frontier:
        frontier_summary = (
            f"`baseline_frontier`: {_percent(baseline_frontier.get('accuracy'), baseline_frontier.get('accuracy_ci95'))}; "
            f"diagnostic cost {_money_interval(baseline_frontier.get('mean_cost_inr_per_dev_conversation'), baseline_frontier.get('mean_cost_inr_ci95'))}."
        )
    else:
        frontier_summary = "`baseline_frontier`: no completed dev artifact."
    chosen_summary = (
        f"`{chosen_name}`: {_percent(chosen.get('accuracy'), chosen.get('accuracy_ci95'))}; "
        f"cost {_money_interval(chosen.get('mean_cost_inr_per_dev_conversation'), chosen.get('mean_cost_inr_ci95'))}."
        if chosen else "TBD (no reportable live/replay finalist)."
    )
    expected_profiles = ["baseline_frontier", "baseline_mid"]
    if chosen_name:
        expected_profiles.append(chosen_name)
    else:
        expected_profiles.append("chosen_configuration (not selected)")
    run_counts: dict[str, int] = {}
    for row in records:
        name = str(row.get("profile", ""))
        run_counts[name] = run_counts.get(name, 0) + 1
    run_count_summary = ", ".join(
        f"{name}={run_counts.get(name, 0)}" for name in expected_profiles
    ) or "expected profiles unavailable because no configuration was selected"
    expected_test_runs = 3
    test_run_count = len(records)
    test_blocker = (grid or {}).get(
        "test_split_blocker",
        "v2 test inputs must be human-reviewed and frozen before final evaluation.",
    )
    test_result_rows = []
    for profile in expected_profiles:
        path = out_dir / "p6" / "test" / profile / f"eval_{profile}.json"
        test = _read_json(path)
        if not test:
            test_result_rows.append(f"| `{profile}` | Not run | TBD | TBD |")
            continue
        aggregate = test.get("aggregate") or {}
        test_result_rows.append(
            f"| `{profile}` | {int(test_run_count > 0)} logged | "
            f"{_percent(aggregate.get('accuracy'), aggregate.get('accuracy_ci95'))} | "
            f"{_money_interval(aggregate.get('mean_cost_inr_per_conversation'), aggregate.get('mean_cost_inr_ci95'))} |"
        )

    route = ((optimized.get("tier0_share_ci95") or {}) if optimized else {})
    tier0 = _percent(optimized.get("tier0_share"), route) if optimized else "TBD"
    report = f"""# Prompt 6 cost, quality, and operating-point report

Generated by `scripts/prompt6_report.py` from saved artifacts. Metrics are not hand-entered.

## Summary

- Fixed product budget: **₹{budget:.2f} ($0.011) per five-turn product conversation**; ₹0.20 per turn. Judge/evaluation costs excluded. The budget is fixed and was not adjusted to results.
- Budget declaration commit: `bdd8199`; predeclared selection rule commit: `{(grid or {}).get('selection_rule_commit', 'missing')}`.
- Five-turn KPI definition: sum product-ledger stages for each non-shadow session with exactly five distinct `turn_index` values; report the mean and bootstrap interval across eligible sessions. The scripted five-turn demo story is a separate per-session illustration, not a substitute for this estimate.
- {mean_cost_status}
- Grid execution note: the first batch reached the 600-second shell limit while `optimized_no_cache` was in progress; incomplete points are resumed in a bounded second batch. Partial runs are not counted as finalists or test-split runs.
- {product_accuracy_status}
- v1 was run before v2 existed; v1 is development-only. The v2 test set remains blocked: {test_blocker}
- Baselines: {baseline_summary} {frontier_summary}
- Chosen configuration: {chosen_summary}
- Scripted five-turn story cost: {story_cost_summary}. If present, this sums the five prewarm API turn ledger costs; it does not replace the exactly-five-turn eligible-session bootstrap KPI.

## Stage table

All stage values below are diagnostic fixture-tariff costs from the optimized FakeLLM dev run; they are not product costs.

| Stage | Mean cost per dev question (95% bootstrap CI) | Sample |
|---|---:|---:|
{chr(10).join(_stage_table(out_dir, optimized))}

## Dev operating points and Pareto chart

Chart: [`out/pareto.png`](pareto.png). It is watermarked diagnostic-only when the grid is not product-reportable.

| Operating point | Run status | Accuracy (95% Wilson CI) | Mean cost per dev conversation (95% bootstrap CI) | Paired accuracy delta vs baseline_mid |
|---|---|---:|---:|---:|
{chr(10).join(points_rows) if points_rows else '| — | no grid artifacts | TBD | TBD | TBD |'}

Selection rule: lowest reportable mean dev cost with accuracy ≥90% and ≥ baseline_mid minus 2 points; a mean-cost tie is broken by the higher Wilson lower bound. No qualifying product point is selected from FakeLLM or fixture-price runs.

## Final test split

| Profile | Status | Accuracy (95% Wilson CI) | Product cost (95% bootstrap CI) |
|---|---|---:|---:|
{chr(10).join(test_result_rows) if test_result_rows else '| — | Not run | TBD | TBD |'}

- Expected final runs: {expected_test_runs}; logged runs: {test_run_count} ({run_count_summary}).
- Held-out budget attainment: {_cost_attainment(out_dir, records, budget)}
- Test-split difference vs `baseline_mid`: TBD — no eligible frozen v2 test run.

## Tier-0 share

Optimized diagnostic dev share: {tier0}. This is not a test-split/product claim.

## Infrastructure and scale diagnostics

- `make measure`: {infra_summary}
- `scripts/scale_model.py`: {scale_summary}
- Assumptions: the load test cycled the v1 dev questions, created isolated sessions, alternated baseline/optimized traffic, and used the test-only tariff; capacity outputs are diagnostic only.
- Test-only stages/prices, when marked, are diagnostics; they are not production capacity or cost claims.

## Security summary

{security_result.group(1) if security_result else 'Security report unavailable; rerun scripts/security_check.py.'} in `out/security_report.md`. Offline Fake-stage demo checks: {demo_security_summary}. These are synthetic checks, not a substitute for live provider replay; see the security report for limitations.

## Policy-update summary

{policy_summary}

## Failure analysis summary

{failure_text}

## Test-run count

`out/test_split_runs.log`: {test_run_count} run records; required when a chosen configuration exists: {expected_test_runs}. No test run is claimed.

## Limitations

- No test-split run was made because the human gold transcriptions, reviewed v2 questions, and human-approved `FROZEN_v2.sha256` are absent. No guard was bypassed.
- No Anthropic/Gemini credentials or reportable model/local-compute/FX prices are configured. FakeLLM and the test tariff are diagnostics only; cost and accuracy values cannot support product claims or budget attainment.
- The v1 evaluation was run before v2 existed. It is development data and is not held-out evidence.
- A live/replay finalist and stability repeats could not be established from available artifacts. No final configuration is claimed.
- No interval or test result has been inferred from absent artifacts. `TBD` means unavailable, not zero or a pass.
"""
    source_paths = {
        "pricing": root / "config" / "pricing.yaml",
        "grid": out_dir / "p6" / "grid_summary.json",
        "test_split_runs": out_dir / "test_split_runs.log",
        "security": out_dir / "security_report.md",
        "demo_security": out_dir / "p6" / "demo_security_checks.json",
        "policy_update": out_dir / "p6" / "policy_update_demo.txt",
        "demo_story": out_dir / "p6" / "demo_session.json",
        "infra": out_dir / "p6" / "infra_measured.json",
        "scale": out_dir / "p6" / "scale_model.json",
        "failure_test": out_dir / "p6" / "failure_analysis_test.md",
        "failure_dev": out_dir / "p6" / "failure_analysis_dev.md",
    }
    for point in points:
        profile = str(point.get("profile", ""))
        if not profile:
            continue
        source_paths[f"eval_{profile}"] = (
            out_dir / "p6" / "dev" / profile / f"eval_{profile}.json"
        )
        source_paths[f"ledger_{profile}"] = (
            out_dir / "p6" / "dev" / profile / "ledger.sqlite"
        )
    source_hashes = {}
    for name, path in source_paths.items():
        source_hashes[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        )
    return report, {
        "generated": True,
        "generated_by": "scripts/prompt6_report.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": source_hashes,
        "test_split_runs": test_run_count,
        "expected_test_split_runs": expected_test_runs,
        "selected_profile": chosen_name,
        "grid_mode": (grid or {}).get("mode"),
        "product_reportable": bool((grid or {}).get("product_reportable")),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    report, metadata = build_report(args.out_dir, args.root)
    destination = args.out_dir / "cost_report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    metadata["report_sha256"] = hashlib.sha256(report.encode("utf-8")).hexdigest()
    (args.out_dir / "cost_report_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {destination}")
    print(f"Generated entirely from saved artifacts; test runs={metadata['test_split_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
