"""Classify wrong answers from a development evaluation report."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "out" / "failure_analysis.md"
CATEGORIES = (
    "retrieval_miss",
    "rerank_drop",
    "generation_error",
    "verify_false_reject",
    "wrong_route",
    "cache_false_hit",
    "false_refusal",
    "false_answer",
    "clarification_error",
)


def _expected_sections(expected: dict[str, Any]) -> set[tuple[str, str]]:
    citations = expected.get("citations")
    if not citations:
        citation = expected.get("citation")
        citations = [citation] if citation else []
    return {
        (str(item.get("file", "")), str(item.get("section", "")))
        for item in citations if isinstance(item, dict)
    }


def classify_failure(item: dict[str, Any]) -> str:
    expected = item.get("expected") or {}
    deterministic = item.get("deterministic") or {}
    trace = item.get("trace") or {}
    kind = item.get("type") or expected.get("type")
    if deterministic.get("correct", False):
        raise ValueError("classify_failure expects an incorrect answer")
    if kind == "clarification":
        return "clarification_error"
    if trace.get("cache_hit") or item.get("cache_hit"):
        return "cache_false_hit"

    verify = trace.get("verify_outcome") or {}
    if verify.get("passed") is False:
        return "verify_false_reject"
    if kind == "out_of_policy":
        return "false_refusal" if item.get("refused") else "false_answer"
    if trace.get("retrieval_accepted") is False:
        return "retrieval_miss"

    wanted_route = expected.get("route") or expected.get("minimum_route")
    actual_route = trace.get("route")
    if wanted_route in {"small", "large"} and actual_route != wanted_route:
        return "wrong_route"
    if kind == "exception" and actual_route == "small":
        return "wrong_route"

    expected_sections = _expected_sections(expected)
    retrieved = {
        (str(chunk.get("file", "")), str(chunk.get("section", "")))
        for chunk in trace.get("retrieved_chunks", [])
    }
    reranked = {
        (str(chunk.get("file", "")), str(chunk.get("section", "")))
        for chunk in trace.get("reranked_chunks", [])
    }
    if expected_sections and not expected_sections.intersection(retrieved):
        return "retrieval_miss"
    if expected_sections and expected_sections.intersection(retrieved) and not expected_sections.intersection(reranked):
        return "rerank_drop"
    if item.get("refused"):
        return "false_refusal"
    return "generation_error"


def analyze_report(report: dict[str, Any]) -> tuple[dict[str, int], dict[str, list[dict[str, Any]]]]:
    if report.get("split", "dev") != "dev":
        raise ValueError("failure analysis is restricted to dev-split runs")
    counts = Counter({category: 0 for category in CATEGORIES})
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in report.get("items", []):
        deterministic = item.get("deterministic") or {}
        if deterministic.get("correct", False):
            continue
        category = classify_failure(item)
        counts[category] += 1
        examples[category].append(item)
    return dict(counts), dict(examples)


def render_report(report: dict[str, Any]) -> str:
    counts, examples = analyze_report(report)
    total_wrong = sum(counts.values())
    lines = [
        "# Development failure analysis",
        "",
        f"- Profile: `{report.get('profile', 'unknown')}`",
        f"- Split: `{report.get('split', 'dev')}`",
        f"- Run mode: `{report.get('llm_mode', 'unknown')}`",
        f"- Wrong answers analyzed: {total_wrong}",
        "",
    ]
    if report.get("llm_mode") == "fake":
        lines.extend([
            "- **TEST-ONLY FakeLLM diagnostic; not product or held-out test evidence.**",
            "",
        ])
    lines.extend([
        "| Category | Count |",
        "|---|---:|",
    ])
    lines.extend(f"| `{category}` | {counts.get(category, 0)} |" for category in CATEGORIES)
    lines.extend(["", "## Examples", ""])
    for category in CATEGORIES:
        for item in examples.get(category, []):
            question = " ⟶ ".join(item.get("question") or [])
            trace = item.get("trace") or {}
            expected = item.get("expected") or {}
            lines.extend([
                f"### {category} — {item.get('id', 'unknown')}",
                "",
                f"- Question: {question}",
                f"- Expected type/source: `{expected.get('type')}` / `{item.get('source_fact_ids', [])}`",
                f"- Answer: {str(item.get('answer', '')).replace(chr(10), ' ')}",
                f"- Route/cache/verify: `{trace.get('route')}` / `{trace.get('cache_hit')}` / `{trace.get('verify_outcome')}`",
                f"- Retrieved IDs: `{trace.get('retrieved_ids', [])}`",
                f"- Reranked IDs: `{trace.get('reranked_ids', [])}`",
                "",
            ])
    if not total_wrong:
        lines.append("No incorrect answers were present in this run.")
    lines.extend([
        "## Classification rules",
        "",
        "Classification is deterministic and assigns one primary cause per wrong answer. "
        "Question-specific expected route labels take precedence; exceptions routed to "
        "small are categorized as `wrong_route`. Explicit verifier failure precedes "
        "refusal classification. `tier0_error` is intentionally not implemented yet.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "out" / "eval_optimized.json")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        counts, _ = analyze_report(report)
        rendered = render_report(report)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Failure analysis failed: {error}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.out}")
    print("Failure categories:")
    for category in CATEGORIES:
        print(f"{category}: {counts.get(category, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
