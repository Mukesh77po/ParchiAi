"""OWNER: B — verify that the primary eval runs came from offline recordings."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "out"
PROFILES = ("baseline_mid", "baseline_frontier", "optimized")


def verify_replay(out_dir: Path = OUT_DIR) -> dict:
    runs = {}
    all_pass = True
    for profile in PROFILES:
        path = out_dir / f"eval_{profile}.json"
        if not path.exists():
            runs[profile] = {"passed": False, "reason": "eval artifact missing"}
            all_pass = False
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            runs[profile] = {"passed": False, "reason": "invalid eval artifact"}
            all_pass = False
            continue
        items = report.get("items") or []
        all_items_replayed = bool(items) and all(
            item.get("replayed") is True for item in items
        )
        judge = report.get("judge") or {}
        judge_replayed = (
            judge.get("mode") == "replay"
            and int(judge.get("rows", 0)) == int(judge.get("replayed_calls", 0))
        )
        passed = (
            report.get("llm_mode") == "replay"
            and report.get("offline") is True
            and report.get("eval_frozen") is True
            and all_items_replayed
            and judge_replayed
        )
        all_pass = all_pass and passed
        runs[profile] = {
            "passed": passed,
            "offline": report.get("offline") is True,
            "eval_frozen": report.get("eval_frozen") is True,
            "questions": len(items),
            "all_model_answers_replayed": all_items_replayed,
            "judge_replayed": judge_replayed,
            "mean_cost_inr_per_conversation": (
                report.get("aggregate", {}).get("mean_cost_inr_per_conversation")
                if report.get("pricing_reportable") else "TBD"
            ),
            "mean_cost_usd_per_conversation": (
                report.get("aggregate", {}).get("mean_cost_usd_per_conversation")
                if report.get("pricing_reportable") else "TBD"
            ),
            "accuracy": (
                report.get("aggregate", {}).get("accuracy")
                if report.get("eval_frozen") else None
            ),
        }
    result = {
        "offline": True,
        "replayed": all_pass,
        "reportable": all(
            isinstance(value.get("mean_cost_inr_per_conversation"), (int, float))
            for value in runs.values()
        ),
        "runs": runs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reproduce.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    result = verify_replay(args.out_dir)
    for profile, run in result["runs"].items():
        print(
            f"{profile}: replay {'PASS' if run['passed'] else 'FAIL'}, "
            f"mean cost {run.get('mean_cost_inr_per_conversation', 'TBD')}, "
            f"accuracy {run.get('accuracy') if run.get('accuracy') is not None else 'TBD'}"
        )
    print(f"Offline replay proof: {'PASS' if result['replayed'] else 'FAIL'}")
    return 0 if result["replayed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
