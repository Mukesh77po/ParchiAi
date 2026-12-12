"""Compare extracted policy_facts with the independently reconciled gold table."""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "data" / "eval" / "gold_tables.yaml"
DEFAULT_DB = ROOT / "out" / "policy_facts.sqlite"


def _contains_tbd(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in {"", "TBD", "TODO"}
    if isinstance(value, dict):
        return not value or any(_contains_tbd(child) for child in value.values())
    if isinstance(value, list):
        return not value or any(_contains_tbd(child) for child in value)
    return value is None


def _expand_keys(keys: dict[str, Any]) -> list[dict[str, Any]]:
    dimensions = {key: value for key, value in keys.items() if key not in {"rule", "unit"}}
    grades = dimensions.get("grade")
    if isinstance(grades, list):
        return [
            {**dimensions, "grade": grade}
            for grade in grades
        ]
    return [dimensions]


def _normalized_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalized_value(child) for key, child in sorted(value.items())}
    if isinstance(value, list):
        return [_normalized_value(child) for child in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            numeric = re.sub(r"[₹,\s]", "", text)
            if re.fullmatch(r"-?\d+(?:\.\d+)?", numeric):
                parsed_num = float(numeric)
                return int(parsed_num) if parsed_num.is_integer() else parsed_num
            return text.casefold()
        return _normalized_value(parsed)
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compare_gold_to_policy_facts(
    gold: dict[str, Any],
    db_path: Path,
    *,
    policy_version: str = "v1.0",
) -> tuple[list[str], int]:
    if gold.get("status") != "agreed":
        raise ValueError("gold_tables.yaml is not reconciled (status must be agreed)")
    entries = gold.get("entries") or []
    numeric = [
        entry for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("keys"), dict)
        and entry["keys"].get("unit")
    ]
    unresolved = [
        str(entry.get("id")) for entry in numeric
        if _contains_tbd(entry.get("value"))
    ]
    if unresolved:
        raise ValueError(
            "gold has unresolved policy-table values: " + ", ".join(unresolved)
        )
    if not db_path.exists():
        raise FileNotFoundError(f"policy_facts database not found: {db_path}")
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(policy_facts)")
        }
        required = {"file", "section", "topic", "keys_json", "value", "unit", "chunk_id", "policy_version"}
        if not required <= columns:
            raise ValueError("policy_facts table is missing required columns")
        rows = [
            dict(row) for row in connection.execute(
                "SELECT file, section, topic, keys_json, value, unit, chunk_id, policy_version "
                "FROM policy_facts WHERE policy_version=?",
                (policy_version,),
            )
        ]
    row_index = {}
    for row in rows:
        key = (
            row["file"], str(row["section"]), row["topic"],
            row["keys_json"], row["unit"],
        )
        row_index.setdefault(key, []).append(row)
    expected_keys: set[tuple[str, str, str, str, str]] = set()
    mismatches: list[str] = []
    comparisons = 0
    for entry in numeric:
        keys = entry["keys"]
        topic = str(keys["rule"])
        unit = str(keys["unit"])
        expected_value = _normalized_value(entry["value"])
        for dimensions in _expand_keys(keys):
            dimensions_json = json.dumps(
                dimensions, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            key = (
                str(entry["file"]), str(entry["section"]), topic,
                dimensions_json, unit,
            )
            expected_keys.add(key)
            matching = row_index.get(key, [])
            comparisons += 1
            if not matching:
                mismatches.append(
                    f"{entry['id']}: missing policy_facts row "
                    f"{entry['file']} §{entry['section']} topic={topic} keys={dimensions}"
                )
                continue
            actual_values = {
                _canonical(_normalized_value(row["value"])): _normalized_value(row["value"])
                for row in matching
            }
            if set(actual_values) != {_canonical(expected_value)}:
                mismatches.append(
                    f"{entry['id']}: gold value {entry['value']!r} != "
                    f"parsed value(s) {sorted(map(repr, actual_values.values()))}"
                )
    for key, matching in row_index.items():
        if key not in expected_keys:
            mismatches.append(
                f"extra policy_facts row: {key[0]} §{key[1]} topic={key[2]} "
                f"keys={key[3]} value={matching[0]['value']!r}"
            )
    return mismatches, comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument(
        "--db", type=Path,
        default=Path(os.getenv("PARCHIAI_POLICY_FACTS_DB", DEFAULT_DB)),
    )
    parser.add_argument("--policy-version", default="v1.0")
    args = parser.parse_args(argv)
    try:
        gold = yaml.safe_load(args.gold.read_text(encoding="utf-8")) or {}
        mismatches, comparisons = compare_gold_to_policy_facts(
            gold, args.db, policy_version=args.policy_version
        )
    except (OSError, ValueError, yaml.YAMLError, sqlite3.Error) as error:
        print(f"Parser check blocked: {error}", file=sys.stderr)
        return 2
    if mismatches:
        print(f"Parser check found {len(mismatches)} mismatch(es) across {comparisons} gold rows:")
        for mismatch in mismatches:
            print(f"- {mismatch}")
        print(
            "Treat mismatches as parser bugs to fix; do not edit the gold table "
            "unless the human transcribers decide the source transcription was wrong."
        )
        return 1
    print(f"Parser check passed: 0 mismatches across {comparisons} gold rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
