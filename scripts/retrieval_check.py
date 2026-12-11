"""Measure registry-citation recall at 3 and 10 on eval questions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import ROOT
from ParchiAi.ingest import ingest
from ParchiAi.retrieve import configure_retriever, retrieve


def _load_questions(path: Path) -> list[dict]:
    questions = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
        questions.append(value)
    return questions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies-dir", type=Path, default=ROOT / "data" / "policies" / "v1.0")
    parser.add_argument("--registry", type=Path, default=ROOT / "data" / "policies" / "fact_registry.yaml")
    parser.add_argument("--eval", dest="eval_path", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    parser.add_argument("--persist-dir", type=Path, default=ROOT / "out" / "chroma")
    parser.add_argument("--policy-version", default="v1.0")
    args = parser.parse_args()

    if not args.registry.exists():
        parser.error(f"Registry file does not exist: {args.registry}")
    if not args.eval_path.exists():
        parser.error(f"Eval file does not exist: {args.eval_path}")
    # Build/replace from the supplied corpus, making this check deterministic
    # and independent of whichever index may already exist locally.
    ingest(args.policies_dir, persist_dir=args.persist_dir, policy_version=args.policy_version)
    configure_retriever(args.persist_dir)
    registry = yaml.safe_load(args.registry.read_text(encoding="utf-8")) or {}
    registry_ids = {item.get("id") for item in registry.get("facts", [])}
    questions = _load_questions(args.eval_path)
    evaluated = 0
    recall3 = 0
    recall10 = 0
    misses: list[tuple[str, str, str]] = []
    for question in questions:
        expected = question.get("expected", {})
        citation = expected.get("citation") or {}
        if not citation:
            continue
        known_fact_ids = set(expected.get("facts", []))
        if known_fact_ids and registry_ids and not (known_fact_ids & registry_ids):
            misses.append((question.get("id", "?"), citation.get("file", "?"),
                           f"registry facts missing: {sorted(known_fact_ids - registry_ids)}"))
            evaluated += 1
            continue
        turns = question.get("turns") or [""]
        query = " ".join(str(turn) for turn in turns)
        chunks = retrieve(query, args.policy_version, 10, ledger=None)
        evaluated += 1
        target = (str(citation.get("file", "")), str(citation.get("section", "")))
        found_at = next(
            (
                rank
                for rank, chunk in enumerate(chunks, 1)
                if (
                    str(chunk.metadata.get("file", "")),
                    str(chunk.metadata.get("section_number", "")),
                ) == target
            ),
            None,
        )
        if found_at is not None and found_at <= 3:
            recall3 += 1
        if found_at is not None and found_at <= 10:
            recall10 += 1
        if found_at is None:
            misses.append((question.get("id", "?"), citation.get("file", "?"),
                           f"section {citation.get('section', '?')} absent from top 10"))
        elif found_at > 3:
            misses.append((question.get("id", "?"), citation.get("file", "?"),
                           f"section {citation.get('section', '?')} ranked {found_at}, outside top 3"))

    if not evaluated:
        print("No citation-bearing eval questions found.")
        return 1
    print(f"Questions evaluated: {evaluated}")
    print(f"Recall@3: {recall3}/{evaluated} = {recall3 / evaluated:.1%}")
    print(f"Recall@10: {recall10}/{evaluated} = {recall10 / evaluated:.1%}")
    for question_id, filename, reason in misses:
        print(f"MISS {question_id} ({filename}): {reason}")
    return 0 if recall3 == evaluated else 1


if __name__ == "__main__":
    raise SystemExit(main())
