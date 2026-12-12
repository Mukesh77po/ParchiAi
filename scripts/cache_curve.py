"""OWNER: B — sweep semantic-cache thresholds and measure paraphrase-pair hits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ParchiAi.config import load_settings
from ParchiAi.stats import wilson_interval
from run_eval import evaluate

OUT_DIR = ROOT / "out"
THRESHOLDS = tuple(round(0.85 + index * 0.01, 2) for index in range(15))


def _svg(points: list[dict[str, Any]], selected: float) -> str:
    width, height = 720, 360
    left, right, top, bottom = 70, 25, 25, 60
    plot_width, plot_height = width - left - right, height - top - bottom

    def px(index: int) -> float:
        return left + (index / max(1, len(points) - 1)) * plot_width

    def py(value: float | None) -> float:
        return top + (1.0 - (value or 0.0)) * plot_height

    hit_line = " ".join(
        f"{px(i):.1f},{py(item.get('hit_rate')):.1f}"
        for i, item in enumerate(points)
    )
    acc_points = [
        f"{px(i):.1f},{py(item.get('accuracy_on_hits')):.1f}"
        for i, item in enumerate(points)
        if item.get("accuracy_on_hits") is not None
    ]
    acc_line = " ".join(acc_points)
    hit_intervals = "".join(
        f'<line x1="{px(i):.1f}" y1="{py((item.get("hit_rate_ci95") or {}).get("low")):.1f}" '
        f'x2="{px(i):.1f}" y2="{py((item.get("hit_rate_ci95") or {}).get("high")):.1f}" '
        'stroke="#1565c0" stroke-width="1"/>'
        for i, item in enumerate(points) if item.get("hit_rate_ci95")
    )
    accuracy_intervals = "".join(
        f'<line x1="{px(i):.1f}" y1="{py((item.get("accuracy_on_hits_ci95") or {}).get("low")):.1f}" '
        f'x2="{px(i):.1f}" y2="{py((item.get("accuracy_on_hits_ci95") or {}).get("high")):.1f}" '
        'stroke="#ef6c00" stroke-width="1"/>'
        for i, item in enumerate(points) if item.get("accuracy_on_hits_ci95")
    )
    selected_index = next(
        (i for i, item in enumerate(points) if item["threshold"] == selected), None
    )
    selected_x = px(selected_index) if selected_index is not None else -1
    x_labels = "".join(
        f'<text x="{px(i):.1f}" y="{height-30}" text-anchor="middle" '
        f'font-size="10">{item["threshold"]:.2f}</text>'
        for i, item in enumerate(points)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{left}" y="16" font-family="sans-serif" font-size="13">Cache hit rate and accuracy on hits</text>
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#555"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#555"/>
{hit_intervals}
{accuracy_intervals}
<polyline points="{hit_line}" fill="none" stroke="#1565c0" stroke-width="2"/>
<polyline points="{acc_line}" fill="none" stroke="#ef6c00" stroke-width="2"/>
<line x1="{selected_x}" y1="{top}" x2="{selected_x}" y2="{height-bottom}" stroke="#555" stroke-dasharray="4 3"/>
<text x="{left}" y="{height-8}" font-family="sans-serif" font-size="11">Threshold (dashed = configured)</text>
{x_labels}
<text x="{width-200}" y="20" font-family="sans-serif" font-size="11" fill="#1565c0">Hit rate</text>
<text x="{width-125}" y="20" font-family="sans-serif" font-size="11" fill="#ef6c00">Accuracy on hits</text>
</svg>
"""


def run_curve(
    *,
    profile: str = "optimized",
    llm_mode: str = "fake",
    limit: int | None = None,
    thresholds: tuple[float, ...] = THRESHOLDS,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    settings = load_settings()
    selected = float(settings["profiles"][profile].get("cache_similarity", 0.95))
    points = []
    for threshold in thresholds:
        report = evaluate(
            profile=profile,
            limit=limit,
            llm_mode=llm_mode,
            judge_mode="none",
            cache_threshold=threshold,
            save_output=False,
        )
        paraphrases = [
            item for item in report["items"]
            if item.get("type") == "paraphrase"
        ]
        hits = [item for item in paraphrases if item.get("cache_hit")]
        correct_hits = [
            item for item in hits if item.get("deterministic", {}).get("correct")
        ]
        count = len(paraphrases)
        hit_rate = len(hits) / count if count else None
        quality_reportable = bool(
            report.get("eval_frozen")
            and report.get("llm_mode") in {"live", "replay"}
        )
        accuracy_on_hits = (
            len(correct_hits) / len(hits)
            if hits and quality_reportable else None
        )
        hit_interval = wilson_interval(len(hits), count) if count else None
        accuracy_interval = (
            wilson_interval(len(correct_hits), len(hits))
            if hits and quality_reportable else None
        )
        points.append({
            "threshold": threshold,
            "paraphrase_pairs_evaluated": count,
            "hits": len(hits),
            "correct_hits": len(correct_hits) if quality_reportable else None,
            "hit_rate": hit_rate,
            "hit_rate_ci95": (
                {"low": hit_interval[0], "high": hit_interval[1]}
                if hit_interval else None
            ),
            "accuracy_on_hits": accuracy_on_hits,
            "accuracy_on_hits_ci95": (
                {"low": accuracy_interval[0], "high": accuracy_interval[1]}
                if accuracy_interval else None
            ),
        })
    output = {
        "profile": profile,
        "llm_mode": llm_mode,
        "quality_reportable": llm_mode in {"live", "replay"},
        "chosen_threshold": selected,
        "threshold": selected,
        "paraphrase_pair_caveat": (
            "Hit rate is measured only on eval questions labelled paraphrase; "
            "it is not a general production traffic hit-rate estimate."
        ),
        "points": points,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache_curve.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "cache_curve.svg").write_text(
        _svg(points, selected), encoding="utf-8"
    )
    return output


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="optimized")
    parser.add_argument("--llm", choices=("fake", "live", "replay"), default="fake")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    result = run_curve(
        profile=args.profile,
        llm_mode=args.llm,
        limit=args.limit,
        out_dir=args.out_dir,
    )
    for item in result["points"]:
        hit_ci = item.get("hit_rate_ci95")
        hit = (
            f"{item['hit_rate']:.1%} (95% Wilson CI "
            f"{hit_ci['low']:.1%}–{hit_ci['high']:.1%})"
            if item["hit_rate"] is not None and hit_ci
            else "TBD (no paraphrase questions)"
        )
        accuracy_ci = item.get("accuracy_on_hits_ci95")
        accuracy = (
            f"{item['accuracy_on_hits']:.1%} (95% Wilson CI "
            f"{accuracy_ci['low']:.1%}–{accuracy_ci['high']:.1%})"
            if item["accuracy_on_hits"] is not None and accuracy_ci
            else "TBD (no cache hits)"
        )
        print(f"{item['threshold']:.2f}: hit rate {hit}; accuracy on hits {accuracy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
