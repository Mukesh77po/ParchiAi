"""Run integration checks using Make when available, with a Python fallback."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys


EVAL_RUNS = (
    ("baseline_mid", None),
    ("baseline_frontier", None),
    ("optimized", None),
    ("optimized", "no_cache"),
    ("optimized", "no_rerank"),
    ("optimized", "no_router"),
    ("optimized", "no_compression"),
    ("optimized", "full_history"),
)


def _eval_commands(python: str, llm: str, judge: str) -> list[list[str]]:
    commands = []
    for profile, disable in EVAL_RUNS:
        command = [
            python, "scripts/run_eval.py", "--profile", profile,
            "--llm", llm, "--judge", judge,
        ]
        if disable:
            command.extend(["--disable", disable])
        commands.append(command)
    commands.extend([
        [python, "scripts/ablate.py"],
        [python, "scripts/cache_curve.py", "--llm", llm],
    ])
    return commands


def _round3_direct_commands(python: str, llm: str, judge: str) -> list[list[str]]:
    measure = [python, "scripts/measure_infra.py"]
    if llm == "fake":
        # This explicitly produces diagnostic/non-reportable throughput only.
        measure.append("--start-api")
    return [
        measure,
        *_eval_commands(python, llm, judge),
        [python, "scripts/ablate.py"],
        [python, "scripts/make_report.py"],
        [python, "scripts/reconcile_deck.py"],
        *_eval_commands(python, "replay", "replay"),
        [python, "scripts/reproduce.py"],
        [python, "scripts/ablate.py"],
        [python, "scripts/make_report.py"],
        [python, "scripts/definition_of_done.py"],
    ]


def _round12_commands(round_number: str, python: str) -> list[list[str]]:
    return {
        "1": [
            [python, "-m", "pytest", "-q"],
            [python, "scripts/check_corpus.py"],
            [python, "scripts/validate_eval.py"],
            [python, "scripts/build_index.py"],
            [python, "scripts/retrieval_check.py"],
        ],
        "2": [
            [python, "-m", "pytest", "-q"],
            [python, "scripts/gate_check.py"],
            [python, "scripts/audit_ledger.py"],
            [python, "scripts/retrieval_check.py"],
        ],
    }[round_number]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=("1", "2", "3"))
    parser.add_argument("--no-make", action="store_true",
                        help="run round 3 Python targets directly")
    parser.add_argument("--llm", choices=("live", "fake", "replay"), default="live")
    parser.add_argument("--judge", choices=("live", "fake", "replay", "none"), default="live")
    args = parser.parse_args(argv)

    make = shutil.which("make") or shutil.which("mingw32-make")
    if args.round == "3" and (args.no_make or make is None):
        commands = _round3_direct_commands(sys.executable, args.llm, args.judge)
        mode = "direct Python targets"
    elif args.round == "3":
        commands = [
            [make, "measure"],
            [make, "eval-all", f"LLM={args.llm}", f"JUDGE={args.judge}"],
            [make, "report"],
            [sys.executable, "scripts/reconcile_deck.py"],
            [make, "reproduce"],
            [sys.executable, "scripts/definition_of_done.py"],
        ]
        mode = f"Make ({make})"
    else:
        commands = _round12_commands(args.round, sys.executable)
        mode = "direct Python checks"

    print(f"Integration round {args.round}: {mode}", flush=True)
    for command in commands:
        print("+", " ".join(command), flush=True)
        try:
            result = subprocess.run(command)
        except FileNotFoundError as error:
            print(
                f"FAIL: executable unavailable: {error}. "
                "For Round 3, use `python scripts/integrate.py 3 --no-make`.",
                file=sys.stderr,
            )
            return 127
        if result.returncode:
            print(f"FAIL: {' '.join(command)} exited {result.returncode}")
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
