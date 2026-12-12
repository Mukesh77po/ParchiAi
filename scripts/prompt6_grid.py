"""Run the declared Prompt 6 dev grid and write diagnostic Pareto artifacts.

The grid never consumes the test split. Fake runs and fixture-priced costs are
explicitly diagnostic and cannot select a product configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import load_settings, load_yaml
from ParchiAi.stats import (
    bootstrap_mean_interval,
    paired_bootstrap_difference,
    wilson_interval,
)

OUT = ROOT / "out"
GRID = (
    "baseline_frontier",
    "baseline_mid",
    "mid_rerank",
    "mid_cache",
    "router_only",
    "router_rerank",
    "router_rerank_compression",
    "small_only",
    "optimized",
    "optimized_no_cache",
    "optimized_no_tier0",
    "optimized_topk3",
    "optimized_topk5",
)
SEED = 2026
BUDGET_INR = float(load_yaml(ROOT / "config" / "pricing.yaml")["cost_budget_inr"])
FIXTURE_PRICING = ROOT / "tests" / "b_pricing_fixture.yaml"


def _ledger_samples(
    path: Path, items: list[dict[str, Any]]
) -> tuple[list[float], list[float]]:
    if not path.exists():
        return [], []
    try:
        with sqlite3.connect(path) as connection:
            rows = connection.execute(
                """SELECT session_id, SUM(cost_inr), SUM(cost_usd),
                          COUNT(DISTINCT turn_index), MAX(created_at)
                   FROM ledger
                   WHERE shadow=0 AND stage <> 'turn_summary'
                   GROUP BY session_id"""
            ).fetchall()
    except sqlite3.Error:
        return [], []
    selected = []
    for item in items:
        question_id = item.get("id")
        if question_id is None:
            continue
        prefix = f"eval-{question_id}-"
        candidates = [row for row in rows if str(row[0]).startswith(prefix)]
        if candidates:
            # If a profile run was interrupted and resumed in the same folder,
            # count only the latest full-run session for each question.
            expected_turns = int(item.get("turn_count") or 1)
            selected.append(max(
                candidates,
                key=lambda row: (
                    int(row[3]) == expected_turns,
                    int(row[3]),
                    str(row[4]),
                ),
            ))
    return (
        [float(row[1] or 0.0) for row in selected],
        [float(row[2] or 0.0) for row in selected],
    )


def _interval(value: tuple[float, float] | None) -> dict[str, float] | None:
    if value is None:
        return None
    return {"low": float(value[0]), "high": float(value[1])}


def _point_from_artifact(profile: str, run_dir: Path, mode: str) -> dict[str, Any]:
    report_path = run_dir / f"eval_{profile}.json"
    if not report_path.exists():
        return {
            "profile": profile,
            "status": "missing",
            "error": "evaluation artifact was not written",
            "mode": mode,
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "profile": profile,
            "status": "invalid",
            "error": "evaluation artifact is incomplete or invalid",
            "mode": mode,
        }
    aggregate = report.get("aggregate") or {}
    items = report.get("items") or []
    costs_inr, costs_usd = _ledger_samples(run_dir / "ledger.sqlite", items)
    cost_inr = sum(costs_inr) / len(costs_inr) if costs_inr else None
    cost_usd = sum(costs_usd) / len(costs_usd) if costs_usd else None
    cost_ci_inr = bootstrap_mean_interval(costs_inr, seed=SEED) if costs_inr else None
    cost_ci_usd = bootstrap_mean_interval(costs_usd, seed=SEED) if costs_usd else None
    return {
        "profile": profile,
        "status": "complete",
        "mode": mode,
        "llm_mode": report.get("llm_mode"),
        "judge_mode": report.get("judge_mode"),
        "seed": report.get("seed", SEED),
        "temperature": report.get("temperature", 0.0),
        "eval_file": report.get("eval_file"),
        "eval_sha256": report.get("eval_sha256"),
        "eval_frozen": report.get("eval_frozen"),
        "pricing_reportable": report.get("pricing_reportable"),
        "count": int(aggregate.get("count", 0)),
        "correct": int(aggregate.get("correct", 0)),
        "accuracy": aggregate.get("accuracy"),
        "accuracy_ci95": aggregate.get("accuracy_ci95"),
        "mean_cost_inr_per_dev_conversation": cost_inr,
        "mean_cost_inr_ci95": _interval(cost_ci_inr),
        "mean_cost_usd_per_dev_conversation": cost_usd,
        "mean_cost_usd_ci95": _interval(cost_ci_usd),
        "cost_basis": (
            "TEST-ONLY fixture tariff; not product-reportable"
            if not report.get("pricing_reportable")
            else "product ledger"
        ),
        "tier0_share": (aggregate.get("route_turns") or {}).get("tier0_share"),
        "tier0_share_ci95": (aggregate.get("route_turns") or {}).get(
            "tier0_share_ci95"
        ),
        "items": report.get("items") or [],
    }


def _paired_to_mid(points: list[dict[str, Any]]) -> None:
    by_name = {point["profile"]: point for point in points}
    baseline = by_name.get("baseline_mid") or {}
    base_items = {
        item.get("id"): bool((item.get("deterministic") or {}).get("correct"))
        for item in baseline.get("items", [])
    }
    for point in points:
        other = {
            item.get("id"): bool((item.get("deterministic") or {}).get("correct"))
            for item in point.get("items", [])
        }
        shared = sorted(key for key in base_items.keys() & other.keys() if key is not None)
        paired = paired_bootstrap_difference(
            [base_items[key] for key in shared],
            [other[key] for key in shared],
            seed=SEED,
        ) if shared else None
        point["paired_accuracy_delta_vs_baseline_mid"] = (
            {
                "difference": paired[0],
                "ci95": _interval(paired[1]),
                "matched_questions": len(shared),
            }
            if paired else None
        )
        point.pop("items", None)


def _select(points: list[dict[str, Any]], mode: str) -> tuple[str | None, str]:
    baseline = next((p for p in points if p["profile"] == "baseline_mid"), None)
    if mode not in {"live", "replay"}:
        return None, "No product selection: diagnostic FakeLLM runs cannot satisfy the predeclared rule."
    if not baseline or not baseline.get("pricing_reportable"):
        return None, "No product selection: reportable baseline_mid live/replay data is unavailable."
    baseline_accuracy = baseline.get("accuracy")
    if not isinstance(baseline_accuracy, (int, float)):
        return None, "No product selection: baseline_mid accuracy is unavailable."
    threshold = max(0.90, float(baseline_accuracy) - 0.02)
    eligible = [
        point for point in points
        if point.get("pricing_reportable")
        and isinstance(point.get("accuracy"), (int, float))
        and point["accuracy"] >= threshold
        and point["accuracy"] >= 0.90
        and isinstance(point.get("mean_cost_inr_per_dev_conversation"), (int, float))
    ]
    if not eligible:
        return None, (
            f"No configuration met both accuracy thresholds "
            f"(baseline_mid={baseline_accuracy:.3f}; required >= {threshold:.3f})."
        )
    eligible.sort(key=lambda p: (
        p["mean_cost_inr_per_dev_conversation"],
        -(p.get("accuracy_ci95") or {}).get("low", 0.0),
        p["profile"],
    ))
    return eligible[0]["profile"], (
        f"Selected lowest-cost qualifying live/replay point; accuracy threshold={threshold:.3f}."
    )


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def write_pareto(
    points: list[dict[str, Any]],
    selected: str | None,
    path: Path,
    *,
    diagnostic_only: bool,
) -> None:
    width, height = 1500, 920
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = _font(30), _font(18), _font(14)
    left, right, top, bottom = 115, 1400, 100, 785
    draw.text((left, 28), "Prompt 6 dev operating points — Pareto view", fill="#17324d",
              font=title_font)
    if diagnostic_only:
        draw.text(
            (left, 68),
            "DIAGNOSTIC ONLY: FakeLLM/test-fixture data; not product costs or accuracy.",
            fill="#a02f2f",
            font=label_font,
        )
    draw.line((left, top, left, bottom), fill="#35485e", width=2)
    draw.line((left, bottom, right, bottom), fill="#35485e", width=2)

    costs = [
        float(point["mean_cost_inr_per_dev_conversation"])
        for point in points
        if isinstance(point.get("mean_cost_inr_per_dev_conversation"), (int, float))
    ]
    max_cost = max([BUDGET_INR * 1.2, *(cost * 1.2 for cost in costs)], default=1.2)
    for step in range(6):
        value = max_cost * step / 5
        x = left + (right - left) * step / 5
        draw.line((x, top, x, bottom), fill="#e8edf2", width=1)
        draw.text((x - 22, bottom + 12), f"{value:.2f}", fill="#35485e", font=small_font)
    for step in range(6):
        value = step / 5
        y = bottom - (bottom - top) * value
        draw.line((left, y, right, y), fill="#e8edf2", width=1)
        draw.text((left - 55, y - 8), f"{value:.0%}", fill="#35485e", font=small_font)
    budget_x = left + (right - left) * min(BUDGET_INR / max_cost, 1)
    draw.line((budget_x, top, budget_x, bottom), fill="#d47a00", width=3)
    draw.text((budget_x + 5, top + 5), "INR 1.00 target (5-turn reference only)", fill="#a35d00",
              font=small_font)
    draw.text(((left + right) // 2 - 65, height - 53),
              "Test-fixture cost per dev conversation (INR; not reportable)",
              fill="#17324d", font=label_font)
    draw.text((18, top - 22), "Accuracy", fill="#17324d", font=label_font)

    point_palette = (
        "#2864a5", "#82368c", "#008b8b", "#c76b00", "#5969b2",
        "#ad3b63", "#627d32", "#a15bb0", "#16804a", "#cc4e00",
        "#0077a8", "#8a6d3b", "#555555",
    )
    colors = {name: point_palette[index % len(point_palette)]
              for index, name in enumerate(GRID)}
    clusters: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for index, point in enumerate(points):
        cost = point.get("mean_cost_inr_per_dev_conversation")
        accuracy = point.get("accuracy")
        if not isinstance(cost, (int, float)) or not isinstance(accuracy, (int, float)):
            continue
        x = left + (right - left) * float(cost) / max_cost
        y = bottom - (bottom - top) * float(accuracy)
        color = colors.get(point["profile"], "#526579")
        if point["profile"] == selected:
            color = "#e34b32"
        cost_ci = point.get("mean_cost_inr_ci95") or {}
        accuracy_ci = point.get("accuracy_ci95") or {}
        if isinstance(cost_ci.get("low"), (int, float)):
            x_low = left + (right - left) * float(cost_ci["low"]) / max_cost
            x_high = left + (right - left) * float(cost_ci["high"]) / max_cost
            draw.line((x_low, y, x_high, y), fill=color, width=2)
            draw.line((x_low, y - 5, x_low, y + 5), fill=color, width=2)
            draw.line((x_high, y - 5, x_high, y + 5), fill=color, width=2)
        if isinstance(accuracy_ci.get("low"), (int, float)):
            y_low = bottom - (bottom - top) * float(accuracy_ci["low"])
            y_high = bottom - (bottom - top) * float(accuracy_ci["high"])
            draw.line((x, y_low, x, y_high), fill=color, width=2)
            draw.line((x - 5, y_low, x + 5, y_low), fill=color, width=2)
            draw.line((x - 5, y_high, x + 5, y_high), fill=color, width=2)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline="white", width=1)
        clusters.setdefault((round(float(cost), 4), round(float(accuracy), 4)), []).append((x, y))
        label = point["profile"]
        if label in {"baseline_mid", "baseline_frontier"} or label == selected:
            offset_y = -28 if label == "baseline_mid" else 8 if label == "baseline_frontier" else -16
            draw.text((x + 9, y + offset_y), label, fill=color, font=small_font)
    for members in clusters.values():
        if len(members) > 1:
            x, y = members[0]
            draw.rounded_rectangle((x + 5, y - 24, x + 34, y - 7), radius=4,
                                  fill="white", outline="#526579", width=1)
            draw.text((x + 9, y - 23), f"×{len(members)}", fill="#35485e",
                      font=small_font)
    footer = (
        f"Selected configuration: {selected}; overlapping markers are counted"
        if selected else
        "No configuration selected; overlapping markers are counted and named in the report."
    )
    draw.text((left, bottom + 53), footer, fill="#a02f2f", font=small_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def run_grid(
    *,
    mode: str = "fake",
    profiles: tuple[str, ...] = GRID,
    root_out: Path = OUT,
    test_fixture_prices: bool | None = None,
    rehydrate_only: bool = False,
) -> dict[str, Any]:
    configured = load_settings().get("profiles", {})
    missing_profiles = sorted(set(profiles) - set(configured))
    if missing_profiles:
        raise ValueError(f"Operating points missing from settings.yaml: {missing_profiles}")
    if mode not in {"fake", "live", "replay"}:
        raise ValueError("mode must be fake, live, or replay")
    if test_fixture_prices is None:
        test_fixture_prices = mode == "fake"
    if mode == "fake" and not test_fixture_prices:
        raise ValueError("Fake diagnostic grid requires explicit fixture pricing")

    grid_out = root_out / "p6" / "dev"
    (root_out / "p6" / "chroma").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "ALLOW_PLACEHOLDER_PRICING": "1",
        "PARCHIAI_EMBEDDING_BACKEND": "hash",
        "PARCHIAI_CHROMA_PATH": str(root_out / "p6" / "chroma"),
        "PARCHIAI_POLICY_FACTS_DB": str(root_out / "p6" / "policy_facts.sqlite"),
    })
    run_statuses = {}
    for profile in (() if rehydrate_only else profiles):
        run_dir = grid_out / profile
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_eval.py"),
            "--profile", profile,
            "--split", "dev",
            "--seed", str(SEED),
            "--llm", mode,
            "--judge", "none",
            "--out-dir", str(run_dir),
            "--ledger", str(run_dir / "ledger.sqlite"),
        ]
        if test_fixture_prices:
            command.extend(["--pricing", str(FIXTURE_PRICING)])
        print(f"Running dev operating point: {profile} ({mode}, seed={SEED})", flush=True)
        process = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if process.returncode:
            print(process.stdout, end="")
            print(process.stderr, end="", file=sys.stderr)
            run_statuses[profile] = {
                "profile": profile,
                "status": "failed",
                "mode": mode,
                "exit_code": process.returncode,
                "error": (process.stderr or process.stdout)[-1500:],
            }
            continue
        print(process.stdout.strip())
        run_statuses[profile] = {"profile": profile, "status": "ran", "mode": mode}

    # Rehydrate the full declared grid from its per-point artifacts. This also
    # permits long Windows runs to be resumed in bounded profile batches.
    points = []
    for profile in GRID:
        run_dir = grid_out / profile
        artifact_point = _point_from_artifact(profile, run_dir, mode)
        if artifact_point.get("status") != "complete" and profile in run_statuses:
            artifact_point.update(run_statuses[profile])
        points.append(artifact_point)
    _paired_to_mid(points)
    selected, selection_reason = _select(points, mode)
    summary = {
        "split": "dev",
        "eval_version": "v1",
        "mode": mode,
        "judge_mode": "none",
        "temperature": 0.0,
        "seed": SEED,
        "cost_budget_inr": BUDGET_INR,
        "fixed_budget": True,
        "test_fixture_prices": bool(test_fixture_prices),
        "product_reportable": mode in {"live", "replay"} and all(
            point.get("pricing_reportable") for point in points
        ),
        "selection_rule_commit": "4ad3e7c",
        "selected_profile": selected,
        "selection_reason": selection_reason,
        "repeat_profiles": [],
        "repeat_reason": (
            "No product finalists: only fake diagnostics are available."
            if mode == "fake" else "Repeat only selected live/replay finalists."
        ),
        "points": points,
        "test_split_runs": 0,
        "test_split_blocker": (
            "v2 questions and human-approved FROZEN_v2.sha256 are absent."
        ),
    }
    output_path = root_out / "p6" / "grid_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_pareto(
        points,
        selected,
        root_out / "pareto.png",
        diagnostic_only=mode == "fake" or not summary["product_reportable"],
    )
    print(f"Selection: {selected or 'none'} — {selection_reason}")
    print(f"Wrote {output_path}")
    print(f"Wrote {root_out / 'pareto.png'}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=("fake", "live", "replay"), default="fake")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--profiles", nargs="*", choices=GRID, default=list(GRID))
    parser.add_argument(
        "--test-fixture-prices", action="store_true",
        help="use test-only tariffs for diagnostics; never product-reportable",
    )
    parser.add_argument(
        "--rehydrate-only", action="store_true",
        help="recompute summary/chart from completed per-profile artifacts without running models",
    )
    args = parser.parse_args(argv)
    run_grid(
        mode=args.llm,
        profiles=tuple(args.profiles),
        root_out=args.out_dir,
        test_fixture_prices=(args.test_fixture_prices or args.llm == "fake"),
        rehydrate_only=args.rehydrate_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
