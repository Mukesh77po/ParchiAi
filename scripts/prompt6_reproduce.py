"""Reproduce the selected Prompt 6 configuration plus both baselines offline."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "out"
SEED = 2026


def main() -> int:
    summary_path = OUT / "p6" / "grid_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("Replay blocked: out/p6/grid_summary.json is missing or invalid.")
        return 1
    selected = summary.get("selected_profile")
    if not selected:
        print(
            "Replay blocked: no product configuration was selected from reportable "
            "live/replay dev results."
        )
        print(
            f"Grid mode={summary.get('mode', 'unknown')}; "
            f"reason={summary.get('selection_reason', 'not recorded')}"
        )
        print("No replay evaluations were started; no test split was touched.")
        return 1

    profiles = list(dict.fromkeys(
        ("baseline_frontier", "baseline_mid", str(selected))
    ))
    replay_root = OUT / "p6" / "replay"
    env = os.environ.copy()
    env.update({
        "OFFLINE": "1",
        "REPLAY": "1",
        "ALLOW_PLACEHOLDER_PRICING": "1",
        "PARCHIAI_EMBEDDING_BACKEND": "hash",
        "PARCHIAI_CHROMA_PATH": str(OUT / "p6" / "chroma"),
        "PARCHIAI_POLICY_FACTS_DB": str(OUT / "p6" / "policy_facts.sqlite"),
    })
    results = {}
    for profile in profiles:
        run_dir = replay_root / profile
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_eval.py"),
            "--profile", profile,
            "--split", "dev",
            "--seed", str(SEED),
            "--llm", "replay",
            "--judge", "replay",
            "--out-dir", str(run_dir),
            "--ledger", str(run_dir / "ledger.sqlite"),
        ]
        run = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if run.stdout:
            print(run.stdout, end="")
        if run.stderr:
            print(run.stderr, end="", file=sys.stderr)
        artifact = run_dir / f"eval_{profile}.json"
        if run.returncode or not artifact.exists():
            results[profile] = {"passed": False, "reason": "replay evaluation failed"}
            continue
        report = json.loads(artifact.read_text(encoding="utf-8"))
        aggregate = report.get("aggregate") or {}
        items = report.get("items") or []
        results[profile] = {
            "passed": (
                report.get("llm_mode") == "replay"
                and report.get("offline") is True
                and report.get("eval_frozen") is True
                and bool(items)
                and all(item.get("replayed") is True for item in items)
            ),
            "accuracy": aggregate.get("accuracy"),
            "accuracy_ci95": aggregate.get("accuracy_ci95"),
            "mean_cost_inr_per_conversation": (
                aggregate.get("mean_cost_inr_per_conversation")
                if report.get("pricing_reportable") else None
            ),
            "mean_cost_inr_ci95": (
                aggregate.get("mean_cost_inr_ci95")
                if report.get("pricing_reportable") else None
            ),
            "items": items,
        }

    baseline = results.get("baseline_mid", {})
    baseline_by_id = {
        item.get("id"): bool((item.get("deterministic") or {}).get("correct"))
        for item in baseline.get("items", [])
    }
    from ParchiAi.stats import paired_bootstrap_difference

    for profile, result in results.items():
        other = {
            item.get("id"): bool((item.get("deterministic") or {}).get("correct"))
            for item in result.get("items", [])
        }
        common = sorted(key for key in baseline_by_id.keys() & other.keys() if key)
        paired = paired_bootstrap_difference(
            [baseline_by_id[key] for key in common],
            [other[key] for key in common],
            seed=SEED,
        ) if common else None
        result["paired_accuracy_delta_vs_baseline_mid"] = (
            {
                "difference": paired[0],
                "ci95": {"low": paired[1][0], "high": paired[1][1]},
                "matched_questions": len(common),
            }
            if paired else None
        )
        accuracy = result.get("accuracy")
        accuracy_ci = result.get("accuracy_ci95") or {}
        cost = result.get("mean_cost_inr_per_conversation")
        cost_ci = result.get("mean_cost_inr_ci95") or {}
        accuracy_text = (
            f"{accuracy:.1%} (95% Wilson CI "
            f"{accuracy_ci.get('low', 0):.1%}–{accuracy_ci.get('high', 0):.1%})"
            if isinstance(accuracy, (int, float)) else "TBD"
        )
        cost_text = (
            f"₹{cost:.6f} (95% bootstrap CI "
            f"₹{cost_ci.get('low', 0):.6f}–₹{cost_ci.get('high', 0):.6f})"
            if isinstance(cost, (int, float)) else "TBD (unpriced)"
        )
        print(
            f"{profile}: cost/conversation {cost_text}; accuracy {accuracy_text}; "
            f"offline replay {'PASS' if result['passed'] else 'FAIL'}"
        )
    selected_result = results.get(str(selected), {})
    paired = selected_result.get("paired_accuracy_delta_vs_baseline_mid") or {}
    if isinstance(paired.get("difference"), (int, float)):
        ci = paired.get("ci95") or {}
        print(
            f"Selected − baseline_mid accuracy: "
            f"{paired['difference'] * 100:+.1f} pp "
            f"(95% paired bootstrap CI "
            f"{ci.get('low', 0) * 100:+.1f} to {ci.get('high', 0) * 100:+.1f} pp)"
        )
    proof = {
        "offline": True,
        "replayed": all(result.get("passed") for result in results.values()),
        "selected_profile": selected,
        "runs": {
            profile: {key: value for key, value in result.items() if key != "items"}
            for profile, result in results.items()
        },
    }
    replay_root.mkdir(parents=True, exist_ok=True)
    (replay_root / "reproduce.json").write_text(
        json.dumps(proof, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if proof["replayed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
