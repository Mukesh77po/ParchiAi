"""Run the acceptance checks for a project integration round."""
import argparse
import shutil
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("round", choices=("1", "2", "3"))
    args = parser.parse_args()
    make = shutil.which("make") or shutil.which("mingw32-make") or "make"
    commands = {
        "1": [
            [sys.executable, "-m", "pytest", "-q"],
            [sys.executable, "scripts/check_corpus.py"],
            [sys.executable, "scripts/validate_eval.py"],
            [sys.executable, "scripts/build_index.py"],
            [sys.executable, "scripts/retrieval_check.py"],
        ],
        "2": [
            [sys.executable, "-m", "pytest", "-q"],
            [sys.executable, "scripts/gate_check.py"],
            [sys.executable, "scripts/audit_ledger.py"],
            [sys.executable, "scripts/retrieval_check.py"],
        ],
        "3": [
            [make, "measure"],
            [make, "eval-all"],
            [make, "report"],
            [sys.executable, "scripts/reconcile_deck.py"],
            [make, "reproduce"],
            [sys.executable, "scripts/definition_of_done.py"],
        ],
    }[args.round]
    for command in commands:
        print("+", " ".join(command), flush=True)
        result = subprocess.run(command)
        if result.returncode:
            print(f"FAIL: {' '.join(command)} exited {result.returncode}")
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
