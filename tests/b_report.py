from __future__ import annotations

import shutil
from pathlib import Path

from scripts.make_report import build_report


ROOT = Path(__file__).resolve().parents[1]


def test_report_emits_tbd_without_measurement_files(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    output = tmp_path / "out"
    report, writeup = build_report(output, tmp_path)

    assert "Measured five-turn cost" in report
    assert "| baseline_mid | TBD | TBD | TBD |" in report
    assert "Five-turn optimized conversation:** TBD" in report
    assert "TBD" in report
    assert "TBD" in writeup
    assert (output / "cost_report.md").exists()
    assert (tmp_path / "WRITEUP.md").exists()
