"""Run the ParchiAi chat entry point as `python -m policypilot.ask`."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.ask import main, run_question  # noqa: E402

__all__ = ["main", "run_question"]


if __name__ == "__main__":
    raise SystemExit(main())
