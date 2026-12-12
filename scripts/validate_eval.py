"""Validate the frozen-shape evaluation set without evaluating model answers."""
from __future__ import annotations

import json
import hashlib
import re
import sys
import argparse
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
V2_COMPOSITION = {
    "single_turn": 26,
    "multi_turn": 18,
    "clarification": 8,
    "out_of_policy": 6,
    "paraphrase": 12,
    "exception": 10,
}
V2_SPLIT_COMPOSITION = {
    "dev": {
        "single_turn": 7,
        "multi_turn": 4,
        "clarification": 2,
        "out_of_policy": 2,
        "paraphrase": 3,
        "exception": 2,
    },
    "test": {
        "single_turn": 19,
        "multi_turn": 14,
        "clarification": 6,
        "out_of_policy": 4,
        "paraphrase": 9,
        "exception": 8,
    },
}


def _normalized_question(text: str) -> str:
    return " ".join(text.casefold().split())


def _same_value(left, right) -> bool:
    return json.dumps(left, ensure_ascii=False, sort_keys=True) == json.dumps(
        right, ensure_ascii=False, sort_keys=True
    )


def _contains_tbd(value) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in {"", "TBD", "TODO"}
    if isinstance(value, dict):
        return not value or any(_contains_tbd(child) for child in value.values())
    if isinstance(value, list):
        return not value or any(_contains_tbd(child) for child in value)
    return value is None


def validate_v2_data(
    questions: list[dict],
    gold: dict,
    *,
    expected_composition: dict[str, int] | None = None,
    expected_split_composition: dict[str, dict[str, int]] | None = None,
) -> list[str]:
    """Validate v2 structure and compare each asserted gold value exactly."""
    errors: list[str] = []
    composition = expected_composition or V2_COMPOSITION
    split_composition = expected_split_composition or V2_SPLIT_COMPOSITION
    gold = gold if isinstance(gold, dict) else {}
    gold_entries = gold.get("entries", [])
    gold_by_id = {
        str(entry.get("id")): entry for entry in gold_entries
        if isinstance(entry, dict) and entry.get("id") is not None
    }
    if gold.get("status") != "agreed":
        errors.append("gold table is not marked status: agreed")
    if len(gold_by_id) != len(gold_entries):
        errors.append("gold table contains duplicate or malformed entry IDs")
    for fact_id, entry in gold_by_id.items():
        if any(field not in entry for field in ("file", "section", "keys", "value")):
            errors.append(f"gold fact {fact_id} is missing required fields")
        elif _contains_tbd(entry.get("keys")) or _contains_tbd(entry.get("value")):
            errors.append(f"gold fact {fact_id} still has an unresolved value")

    ids = [str(item.get("id") or "").strip() for item in questions]
    if any(not qid for qid in ids):
        errors.append("every v2 question must have an id")
    if len(ids) != len(set(ids)):
        errors.append("v2 question IDs are not unique")
    by_id = {str(item.get("id")): item for item in questions}
    counts = Counter(item.get("expected", {}).get("type") for item in questions)
    if len(questions) != sum(composition.values()):
        errors.append(
            f"expected {sum(composition.values())} v2 questions, found {len(questions)}"
        )
    for kind, count in composition.items():
        if counts[kind] != count:
            errors.append(f"{kind}: expected {count}, found {counts[kind]}")

    split_counts: dict[str, Counter] = {
        "dev": Counter(), "test": Counter(),
    }
    dev_text: set[str] = set()
    test_text: list[tuple[str, str]] = []
    paraphrase_targets: list[str] = []
    for item in questions:
        qid = str(item.get("id", "<missing id>"))
        expected = item.get("expected") or {}
        kind = expected.get("type")
        split = item.get("split")
        if split not in {"dev", "test"}:
            errors.append(f"{qid}: split must be dev or test")
        else:
            split_counts[split][kind] += 1
        turns = item.get("turns")
        if not isinstance(turns, list) or not turns or not all(
            isinstance(turn, str) and turn.strip() for turn in turns
        ):
            errors.append(f"{qid}: turns must be a non-empty list of non-empty strings")
            turns = []
        normalized = {_normalized_question(turn) for turn in turns}
        if split == "dev":
            dev_text.update(normalized)
        elif split == "test":
            test_text.extend((qid, text) for text in normalized)

        source_ids = item.get("source_fact_ids")
        gold_values = expected.get("gold_values")
        if (
            not isinstance(source_ids, list)
            or any(not isinstance(value, str) or not value.strip() for value in source_ids)
            or len(source_ids) != len(set(source_ids))
        ):
            errors.append(f"{qid}: source_fact_ids must be a unique list")
            source_ids = []
        if not isinstance(gold_values, dict):
            errors.append(f"{qid}: expected.gold_values must be a mapping")
            gold_values = {}
        if set(map(str, source_ids)) != set(map(str, gold_values)):
            errors.append(f"{qid}: source_fact_ids and expected.gold_values IDs differ")
        for fact_id in source_ids:
            fact_id = str(fact_id)
            gold_entry = gold_by_id.get(fact_id)
            if gold_entry is None:
                errors.append(f"{qid}: unknown gold fact {fact_id}")
                continue
            actual = gold_values.get(fact_id)
            if not _same_value(actual, gold_entry.get("value")):
                errors.append(
                    f"{qid}: expected.gold_values[{fact_id}] does not equal gold value"
                )
        if kind == "paraphrase":
            target_id = expected.get("paraphrase_of")
            paraphrase_targets.append(str(target_id))
            target = by_id.get(str(target_id))
            if not target:
                errors.append(f"{qid}: paraphrase_of must reference a real question")
            elif target.get("split") != split:
                errors.append(f"{qid}: paraphrase and source must be in the same split")
            elif not _same_value(target.get("expected", {}).get("gold_values"), gold_values):
                errors.append(f"{qid}: paraphrase and source gold values differ")
            elif target.get("expected", {}).get("type") in {"out_of_policy", "clarification"}:
                errors.append(f"{qid}: paraphrase target must be answerable")
        elif expected.get("paraphrase_of") is not None:
                errors.append(f"{qid}: only paraphrases may set paraphrase_of")

    expected_paraphrases = composition.get("paraphrase", 0)
    if len(paraphrase_targets) != expected_paraphrases:
        errors.append(
            f"expected {expected_paraphrases} paraphrase links, found {len(paraphrase_targets)}"
        )
    if len(set(paraphrase_targets)) != len(paraphrase_targets):
        errors.append("paraphrase variants must point to distinct source questions")

    for split, expected_counts in split_composition.items():
        total = sum(split_counts[split].values())
        expected_total = sum(expected_counts.values())
        if total != expected_total:
            errors.append(f"{split}: expected {expected_total} questions, found {total}")
        for kind, count in expected_counts.items():
            if split_counts[split][kind] != count:
                errors.append(
                    f"{split}/{kind}: expected {count}, found {split_counts[split][kind]}"
                )
    for qid, text in test_text:
        if text in dev_text:
            errors.append(f"{qid}: test question text overlaps dev")
    return errors


def validate_v2_file(
    eval_path: Path,
    gold_path: Path,
    frozen_path: Path | None = None,
    *,
    require_frozen: bool = False,
    expected_composition: dict[str, int] | None = None,
    expected_split_composition: dict[str, dict[str, int]] | None = None,
) -> tuple[list[str], int, dict[str, int]]:
    errors: list[str] = []
    questions: list[dict] = []
    for line_no, line in enumerate(eval_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            errors.append(f"line {line_no}: blank lines are not allowed")
            continue
        try:
            questions.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8")) or {}
    errors.extend(validate_v2_data(
        questions,
        gold,
        expected_composition=expected_composition,
        expected_split_composition=expected_split_composition,
    ))
    registry_data = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    registry = {fact["id"]: fact for fact in registry_data.get("facts", [])}
    section_text: dict[tuple[str, str], str] = {}
    for policy_path in POLICY_DIR.glob("*.md"):
        text = policy_path.read_text(encoding="utf-8")
        headings = list(re.finditer(r"(?m)^##\s+(\d+(?:\.\d+)*)\s+.+$", text))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            section_text[(policy_path.name, heading.group(1))] = text[heading.end():end]
    for question in questions:
        qid = question.get("id", "<missing id>")
        expected = question.get("expected") or {}
        kind = expected.get("type")
        for fact_id in expected.get("facts") or []:
            fact = registry.get(fact_id)
            if fact is None:
                errors.append(f"{qid}: unknown registry fact {fact_id}")
            elif kind in {"out_of_policy", "clarification"}:
                errors.append(f"{qid}: {kind} question must not map to a registry fact")
            else:
                citation = expected.get("citation") or {}
                if (
                    citation.get("file") != fact["file"]
                    or str(citation.get("section")) != str(fact["section"])
                ):
                    errors.append(f"{qid}: citation does not match registry fact {fact_id}")
        citation = expected.get("citation") or {}
        section = section_text.get((
            str(citation.get("file", "")),
            str(citation.get("section", "")),
        ))
        if section is None:
            errors.append(f"{qid}: citation does not resolve to a policy section")
        elif kind not in {"out_of_policy", "clarification"}:
            for phrase in expected.get("answer_contains") or []:
                if str(phrase).casefold() not in section.casefold():
                    errors.append(f"{qid}: expected string {phrase!r} is absent from cited section")
    frozen_hash = None
    if frozen_path and frozen_path.exists():
        for line in frozen_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*([0-9a-fA-F]{64})\b", line)
            if match:
                frozen_hash = match.group(1).lower()
                break
        actual_hash = hashlib.sha256(eval_path.read_bytes()).hexdigest()
        if frozen_hash is None:
            errors.append(f"{frozen_path.name} has no valid SHA-256 entry")
        elif actual_hash != frozen_hash:
            errors.append(f"{eval_path.name} differs from {frozen_path.name}")
    elif require_frozen:
        errors.append("v2 is not frozen; human review and approval are required")
    counts = dict(Counter(
        item.get("expected", {}).get("type") for item in questions
    ))
    return errors, len(questions), counts


def main(argv: list[str] | None = None) -> int:
    global EVAL_PATH, FROZEN_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "eval" / "gold_tables.yaml")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--require-frozen", action="store_true")
    args = parser.parse_args(argv)
    if args.version == "v2":
        eval_path = args.eval or ROOT / "data" / "eval" / "questions_v2.jsonl"
        frozen_path = args.frozen or ROOT / "data" / "eval" / "FROZEN_v2.sha256"
        try:
            errors, count, counts = validate_v2_file(
                eval_path, args.gold, frozen_path,
                require_frozen=args.require_frozen,
            )
        except (OSError, yaml.YAMLError) as error:
            print(f"Eval validation failed: {error}")
            return 1
        if errors:
            print(f"V2 eval validation failed: {len(errors)} issue(s)")
            for error in errors:
                print(f"- {error}")
            return 1
        print(f"V2 eval validation passed: {count} questions; " + ", ".join(
            f"{kind}={counts.get(kind, 0)}" for kind in V2_COMPOSITION
        ))
        if frozen_path.exists():
            print(f"V2 checksum verified: {hashlib.sha256(eval_path.read_bytes()).hexdigest()}")
        else:
            print("V2 is not frozen; human review and approval are still required.")
        return 0

    EVAL_PATH = args.eval or ROOT / "data" / "eval" / "questions.jsonl"
    FROZEN_PATH = args.frozen or ROOT / "data" / "eval" / "FROZEN.sha256"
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
