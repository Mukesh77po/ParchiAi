"""Report evidence-backed pass/fail status for the five hackathon deliverables."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.types import STAGES

OUT = ROOT / "out"


def _read_json(paths: list[Path]) -> tuple[Path | None, Any]:
    for path in paths:
        if not path.exists():
            continue
        try:
            return path, json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None, None


def _proof_flag(data: Any, *names: str) -> bool:
    if isinstance(data, dict):
        for name in names:
            value = data.get(name)
            if value is True:
                return True
            if isinstance(value, str) and value.casefold() in {"pass", "passed", "success", "ok"}:
                return True
        return any(_proof_flag(value, *names) for value in data.values())
    if isinstance(data, list):
        return any(_proof_flag(value, *names) for value in data)
    return False


def _check_gate() -> tuple[bool, str]:
    path, data = _read_json([
        OUT / "gate_check.json",
        OUT / "gate_result.json",
        OUT / "gate_check" / "result.json",
    ])
    if path is None:
        for text_path in (OUT / "gate_check.md", OUT / "gate_result.md"):
            if text_path.exists():
                content = text_path.read_text(encoding="utf-8").casefold()
                passed = "gate result: 9/9" in content or "gate passed" in content
                restarted = "restart" in content and "pass" in content
                live = "test-only" not in content and "fake" not in content
                return passed and restarted and live, (
                    f"{text_path} (passed={passed}, restart={restarted}, live={live})"
                )
        return False, "no persisted live gate result found"
    passed = _proof_flag(data, "passed", "success", "gate_passed")
    restarted = _proof_flag(data, "restart_survived", "restart_passed", "restarted")
    live = not bool(data.get("test_only")) if isinstance(data, dict) else False
    ok = passed and restarted and live
    return ok, f"{path} (passed={passed}, restart={restarted}, live={live})"


def _check_answer_grounding() -> tuple[bool, str]:
    candidates = [
        OUT / "eval_answers.jsonl",
        OUT / "answers.jsonl",
        OUT / "eval" / "optimized" / "answers.jsonl",
        OUT / "eval" / "answers.jsonl",
    ]
    candidates.extend(sorted((OUT / "eval").glob("**/*answer*.jsonl")) if (OUT / "eval").exists() else [])
    answer_file = next((path for path in candidates if path.exists()), None)
    if answer_file is None:
        return False, "no persisted answer set found"
    answers = []
    try:
        for line in answer_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                answers.append(json.loads(line))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"could not parse {answer_file}: {type(error).__name__}"
    def grounded_or_clarified(row):
        if row.get("clarification_requested") or row.get("type") == "clarification":
            return bool(row.get("clarification_requested")) and str(
                row.get("answer", "")
            ).count("?") == 1
        return bool(row.get("refused") or row.get("citations")) and (
            row.get("refused")
            or ("§" in str(row.get("answer", "")) and "[" in str(row.get("answer", "")))
        )

    every_answer_cited = all(grounded_or_clarified(row) for row in answers)
    refused_gap_ids = {
        str(row.get("question_id") or row.get("id"))
        for row in answers if row.get("refused") is True
    }
    gap_refusal = {"Q25", "Q26", "Q27"} <= refused_gap_ids
    return every_answer_cited and gap_refusal, (
        f"{answer_file} ({len(answers)} answers, citations={every_answer_cited}, "
        f"three_gap_refusals={gap_refusal})"
    )


def _check_ledger() -> tuple[bool, str]:
    path = OUT / "ledger.sqlite"
    if not path.exists():
        return False, "out/ledger.sqlite is missing"
    try:
        with sqlite3.connect(path) as connection:
            rows = connection.execute("SELECT DISTINCT stage FROM ledger WHERE shadow=0").fetchall()
        present = {row[0] for row in rows}
    except sqlite3.Error as error:
        return False, f"ledger query failed: {type(error).__name__}"
    missing = set(STAGES) - present
    return not missing, f"{path} (missing stages={sorted(missing)})"


def _check_ablation() -> tuple[bool, str]:
    path, data = _read_json([
        OUT / "ablation_results.json",
        OUT / "ablation_table.json",
        OUT / "eval" / "ablation_results.json",
    ])
    if path is None:
        csv_paths = [
            OUT / "ablation_results.csv",
            OUT / "ablation.csv",
            OUT / "ablation_table.csv",
        ]
        csv_path = next((path for path in csv_paths if path.exists()), None)
        if csv_path is not None:
            lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            count = max(0, len(lines) - 1)
            return count >= 5, f"{csv_path} ({count} result rows)"
        return False, "ablation results are missing"
    if isinstance(data, list):
        count = len(data)
    elif isinstance(data, dict):
        rows = data.get("ablations") or data.get("runs") or data.get("results") or []
        count = len(rows) if isinstance(rows, list) else 0
    else:
        count = 0
    return count >= 5, f"{path} ({count} ablation runs)"


def _check_cache_curve() -> tuple[bool, str]:
    path, data = _read_json([
        OUT / "cache_curve.json",
        OUT / "cache_curve" / "results.json",
    ])
    if path is None:
        csv_path = OUT / "cache_curve.csv"
        if csv_path.exists():
            try:
                with csv_path.open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    rows = list(reader)
                threshold_values = [
                    row.get("threshold") or row.get("similarity_threshold")
                    for row in rows
                ]
                marked = any(value not in (None, "") for value in threshold_values)
                return bool(rows) and marked, (
                    f"{csv_path} ({len(rows)} rows, threshold_marked={marked})"
                )
            except OSError as error:
                return False, f"{csv_path} could not be read: {type(error).__name__}"
        return False, "cache curve artifact is missing"
    threshold = None
    if isinstance(data, dict):
        threshold = data.get("threshold")
        if threshold is None:
            threshold = (data.get("config") or {}).get("threshold")
    return threshold is not None, f"{path} (threshold={threshold if threshold is not None else 'missing'})"


def _check_replay() -> tuple[bool, str]:
    path, data = _read_json([
        OUT / "p6" / "replay" / "reproduce.json",
        OUT / "reproduce.json",
        OUT / "replay_proof.json",
        OUT / "reproduction_result.json",
    ])
    if path is None:
        for text_path in (OUT / "reproduce.md", OUT / "replay_proof.md"):
            if text_path.exists():
                content = text_path.read_text(encoding="utf-8").casefold()
                offline = "offline=1" in content or "network disabled" in content or "offline replay" in content
                replayed = "replay" in content and ("pass" in content or "success" in content)
                return offline and replayed, f"{text_path} (offline={offline}, replayed={replayed})"
        return False, "no replay/offline proof artifact found"
    offline = _proof_flag(data, "offline", "network_disabled", "offline_mode")
    replayed = _proof_flag(data, "replayed", "replay_passed", "recordings_served")
    return offline and replayed, f"{path} (offline={offline}, replayed={replayed})"


def _check_cost_report() -> tuple[bool, str]:
    paths = [
        OUT / "cost_report.md",
        OUT / "cost_breakdown.md",
        OUT / "report" / "cost_report.md",
    ]
    path = next((item for item in paths if item.exists()), None)
    if path is None:
        return False, "cost_report.md is missing"
    content = path.read_text(encoding="utf-8").casefold()
    has_assumptions = "assumption" in content
    has_limits = "limitation" in content or "not reportable" in content or "tbd" in content
    return has_assumptions and has_limits, f"{path} (assumptions={has_assumptions}, limitations={has_limits})"


def _check_quality_report() -> tuple[bool, str]:
    path, data = _read_json([
        OUT / "quality_report.json",
        OUT / "quality_report.md",
    ])
    if path is None:
        return False, "quality report is missing"
    if not isinstance(data, dict):
        return False, f"{path} is not a reportable JSON quality artifact"
    reportable = bool(data.get("reportable"))
    accuracy = data.get("accuracy")
    frozen = bool(data.get("eval_frozen"))
    passed = reportable and frozen and isinstance(accuracy, (int, float))
    return passed, (
        f"{path} (reportable={reportable}, frozen={frozen}, accuracy="
        f"{accuracy if accuracy is not None else 'TBD'})"
    )


def _check_deck() -> tuple[bool, str]:
    path = OUT / "deck_reconciliation.md"
    return path.exists(), str(path) if path.exists() else f"{path} is missing"


def _p6_grid() -> dict[str, Any]:
    _, value = _read_json([OUT / "p6" / "grid_summary.json"])
    return value if isinstance(value, dict) else {}


def _check_report_intervals_and_provenance() -> tuple[bool, str]:
    report = OUT / "cost_report.md"
    metadata_path = OUT / "cost_report_metadata.json"
    if not report.exists() or not metadata_path.exists():
        return False, "cost_report.md or its generated-artifact metadata is missing"
    try:
        content = report.read_text(encoding="utf-8")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"report metadata unreadable: {type(error).__name__}"
    import hashlib

    actual_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    intervals = "95% wilson" in content.casefold() and "95% bootstrap ci" in content.casefold()
    generated = (
        metadata.get("generated") is True
        and metadata.get("generated_by") == "scripts/prompt6_report.py"
        and metadata.get("report_sha256") == actual_hash
        and isinstance(metadata.get("source_sha256"), dict)
        and bool(metadata.get("source_sha256"))
        and "metrics are not hand-entered" in content.casefold()
    )
    return intervals and generated, (
        f"intervals={intervals}, generated/hash-verified={generated}"
    )


def _check_p6_test_runs_once_per_profile() -> tuple[bool, str]:
    grid = _p6_grid()
    selected = grid.get("selected_profile")
    log = OUT / "test_split_runs.log"
    records = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    expected = {"baseline_frontier", "baseline_mid"}
    if isinstance(selected, str) and selected:
        expected.add(selected)
    else:
        blocker = grid.get("test_split_blocker", "held-out inputs are unavailable")
        return False, (
            f"selected product configuration is missing; observed {len(records)} "
            "test-run records; once selected, expected exactly "
            "baseline_frontier, baseline_mid, and selected configuration; "
            f"test gate: {blocker}"
        )
    counts: dict[str, int] = {}
    for record in records:
        profile = str(record.get("profile", ""))
        counts[profile] = counts.get(profile, 0) + 1
    exact = set(counts) == expected and all(counts[name] == 1 for name in expected)
    return exact, f"expected exactly once each {sorted(expected)}; observed {counts}"


def _check_rule_committed_before_dev() -> tuple[bool, str]:
    grid = _p6_grid()
    rule_commit = str(grid.get("selection_rule_commit") or "")
    if not rule_commit:
        return False, "grid summary lacks the predeclared-rule commit SHA"
    result = subprocess.run(
        ["git", "show", "-s", "--format=%ct", rule_commit],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode or not result.stdout.strip().isdigit():
        return False, f"could not resolve selection-rule commit {rule_commit}"
    commit_time = int(result.stdout.strip())
    run_artifacts = []
    for point in grid.get("points") or []:
        profile = point.get("profile")
        if profile:
            path = OUT / "p6" / "dev" / str(profile) / f"eval_{profile}.json"
            if path.exists():
                run_artifacts.append(path)
    if not run_artifacts:
        return False, f"no dev artifacts to compare against rule commit {rule_commit[:8]}"
    first_run_time = min(path.stat().st_mtime for path in run_artifacts)
    passed = commit_time <= first_run_time
    return passed, (
        f"rule commit={rule_commit[:8]} ({commit_time}), "
        f"first dev artifact mtime={int(first_run_time)}"
    )


def _check_pareto() -> tuple[bool, str]:
    path = OUT / "pareto.png"
    return path.exists() and path.stat().st_size > 0, (
        f"{path} ({path.stat().st_size} bytes)" if path.exists()
        else f"{path} is missing"
    )


def evaluate() -> dict[str, tuple[bool, str]]:
    prototype = (ROOT / "app" / "streamlit_app.py").exists() and (ROOT / "app" / "launch.py").exists()
    cost_report = any((OUT / name).exists() for name in ("cost_report.md", "cost_breakdown.md"))
    savings = any((OUT / name).exists() for name in (
        "savings_evidence.md", "savings_evidence.json", "eval_summary.json",
    ))
    optimization_writeup = (ROOT / "WRITEUP.md").exists() or (OUT / "optimization_writeup.md").exists()
    quality_report = _check_quality_report()
    return {
        "make reproduce works": _check_replay(),
        "gate check passes including after restart": _check_gate(),
        "answers cite evidence and all three gaps refuse": _check_answer_grounding(),
        "ledger has all 10 stages including allocations": _check_ledger(),
        "ablation table contains five runs": _check_ablation(),
        "cache curve exists with threshold marked": _check_cache_curve(),
        "replay works with network disabled": _check_replay(),
        "cost_report.md states limitations and assumptions": _check_cost_report(),
        "deck_reconciliation.md exists": _check_deck(),
        "P6 report includes intervals and generated-artifact provenance": _check_report_intervals_and_provenance(),
        "test split ran exactly once per required profile": _check_p6_test_runs_once_per_profile(),
        "selection rule was committed before dev runs": _check_rule_committed_before_dev(),
        "Pareto chart exists": _check_pareto(),
        "P6 deck reconciliation exists": _check_deck(),
        "offline replay proof exists": _check_replay(),
        "deliverable: prototype": (prototype, "Streamlit app and launcher"),
        "deliverable: cost breakdown": (cost_report, "cost report artifact"),
        "deliverable: savings evidence": (savings, "eval/savings evidence artifact"),
        "deliverable: optimization write-up": (optimization_writeup, "WRITEUP.md or out/optimization_writeup.md"),
        "deliverable: quality report": quality_report,
    }


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "definition_of_done.json")
    args = parser.parse_args(argv)
    results = evaluate()
    for name, (passed, details) in results.items():
        print(f"{'PASS' if passed else 'FAIL'} {name}: {details}")
    summary = {
        "checks": [
            {"name": name, "passed": passed, "details": details}
            for name, (passed, details) in results.items()
        ],
        "passed": sum(passed for passed, _ in results.values()),
        "total": len(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Definition of done: {summary['passed']}/{summary['total']} checks passed")
    print(f"Wrote {args.output}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
