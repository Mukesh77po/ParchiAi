"""Validate the frozen-shape evaluation set without evaluating model answers."""
from __future__ import annotations

import json
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"
REGISTRY_PATH = ROOT / "data" / "policies" / "fact_registry.yaml"
POLICY_DIR = ROOT / "data" / "policies" / "v1.0"
FROZEN_PATH = ROOT / "data" / "eval" / "FROZEN.sha256"
REQUIRED_COUNTS = {
    "single_turn": 12,
    "multi_turn": 8,
    "clarification": 4,
    "out_of_policy": 3,
    "paraphrase": 8,
    "exception": 5,
}


def main() -> int:
    errors: list[str] = []
    questions = []
    for line_no, line in enumerate(EVAL_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            errors.append(f"line {line_no}: blank lines are not allowed")
            continue
        try:
            questions.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")

    ids = [item.get("id") for item in questions]
    if len(ids) != len(set(ids)):
        errors.append("question IDs are not unique")
    by_id = {item.get("id"): item for item in questions}
    counts = Counter(item.get("expected", {}).get("type") for item in questions)
    for kind, expected_count in REQUIRED_COUNTS.items():
        if counts[kind] != expected_count:
            errors.append(f"{kind}: expected {expected_count}, found {counts[kind]}")
    if len(questions) != 40:
        errors.append(f"expected exactly 40 questions, found {len(questions)}")

    registry_data = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    registry = {fact["id"]: fact for fact in registry_data.get("facts", [])}
    section_text: dict[tuple[str, str], str] = {}
    for path in POLICY_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        headings = list(re.finditer(r"(?m)^##\s+(\d+(?:\.\d+)*)\s+.+$", text))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            section_text[(path.name, heading.group(1))] = text[heading.end():end]

    for item in questions:
        qid = item.get("id", "<missing id>")
        expected = item.get("expected", {})
        kind = expected.get("type")
        if not isinstance(item.get("turns"), list) or not item["turns"]:
            errors.append(f"{qid}: turns must be a non-empty list")
        for fact_id in expected.get("facts", []):
            fact = registry.get(fact_id)
            if fact is None:
                errors.append(f"{qid}: unknown registry fact {fact_id}")
            elif kind in {"out_of_policy", "clarification"}:
                errors.append(f"{qid}: {kind} question must not map to a registry fact")
            else:
                citation = expected.get("citation", {})
                if citation.get("file") != fact["file"] or str(citation.get("section")) != str(fact["section"]):
                    errors.append(f"{qid}: citation does not match registry fact {fact_id}")

        citation = expected.get("citation", {})
        section = section_text.get((citation.get("file", ""), str(citation.get("section", ""))))
        if section is None:
            errors.append(f"{qid}: citation does not resolve to a real policy section")
        elif kind not in {"out_of_policy", "clarification"}:
            for phrase in expected.get("answer_contains", []):
                if phrase.casefold() not in section.casefold():
                    errors.append(f"{qid}: expected string {phrase!r} is absent from cited section")

        if kind == "out_of_policy" and expected.get("facts"):
            errors.append(f"{qid}: gap question maps to registry facts")
        if kind == "paraphrase":
            target = expected.get("paraphrase_of")
            if not target or target not in by_id:
                errors.append(f"{qid}: paraphrase_of must reference a real question")
            elif by_id[target].get("expected", {}).get("type") in {"out_of_policy", "clarification"}:
                errors.append(f"{qid}: paraphrase target must be answerable")
        elif expected.get("paraphrase_of") is not None:
            errors.append(f"{qid}: only paraphrases may set paraphrase_of")

    # The eight paraphrase items each form a pair with a distinct source question.
    paraphrases = [
        item for item in questions
        if item.get("expected", {}).get("type") == "paraphrase"
    ]
    targets = [item.get("expected", {}).get("paraphrase_of") for item in paraphrases]
    if len(set(targets)) != 8:
        errors.append("8 paraphrase questions must form 8 distinct source/variant pairs")
    for item in paraphrases:
        target_id = item.get("expected", {}).get("paraphrase_of")
        target = by_id.get(target_id)
        if target and item.get("expected", {}).get("facts", []) != target.get("expected", {}).get("facts", []):
            errors.append(f"{item.get('id')}: paraphrase and source expected facts differ")

    frozen_hash = None
    if FROZEN_PATH.exists():
        for line in FROZEN_PATH.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*([0-9a-fA-F]{64})\b", line)
            if match:
                frozen_hash = match.group(1).lower()
                break
        actual_hash = hashlib.sha256(EVAL_PATH.read_bytes()).hexdigest()
        if frozen_hash is None:
            errors.append("FROZEN.sha256 has no valid SHA-256 entry")
        elif actual_hash != frozen_hash:
            errors.append("questions.jsonl differs from FROZEN.sha256")

    if errors:
        print(f"Eval validation failed: {len(errors)} issue(s)")
        for error in errors:
            print(f"- {error}")
        return 1
    counts_text = ", ".join(f"{kind}={counts[kind]}" for kind in REQUIRED_COUNTS)
    print(f"Eval validation passed: 40 questions ({counts_text}); 8 paraphrase pairs.")
    if frozen_hash:
        print(f"Eval checksum verified: {frozen_hash}")
    else:
        print("Evaluation set is not frozen; human review is still required.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
