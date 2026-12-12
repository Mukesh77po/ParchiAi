"""Reconcile two independent human transcriptions into the agreed gold table."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "eval"
FIELDS = ("file", "section", "keys", "value")


def _load(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"{path}: expected a YAML mapping with an entries list")
    entries: dict[str, dict[str, Any]] = {}
    for number, entry in enumerate(data["entries"], 1):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {number} is not a mapping")
        missing = [field for field in ("id", *FIELDS) if field not in entry]
        if missing:
            raise ValueError(f"{path}: entry {number} missing {', '.join(missing)}")
        fact_id = str(entry["id"])
        if fact_id in entries:
            raise ValueError(f"{path}: duplicate entry id {fact_id}")
        entries[fact_id] = {field: entry[field] for field in FIELDS}
    return data, entries


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _unresolved(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in {"", "TBD", "TODO"}
    if isinstance(value, dict):
        return not value or any(_unresolved(item) for item in value.values())
    if isinstance(value, list):
        return not value or any(_unresolved(item) for item in value)
    return value is None


def compare_transcriptions(a_path: Path, b_path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    _, a_entries = _load(a_path)
    _, b_entries = _load(b_path)
    disagreements: list[str] = []
    a_ids, b_ids = set(a_entries), set(b_entries)
    for fact_id in sorted(a_ids - b_ids):
        disagreements.append(f"{fact_id}: present only in A")
    for fact_id in sorted(b_ids - a_ids):
        disagreements.append(f"{fact_id}: present only in B")
    for fact_id in sorted(a_ids & b_ids):
        for field in FIELDS:
            a_value, b_value = a_entries[fact_id][field], b_entries[fact_id][field]
            if _canonical(a_value) != _canonical(b_value):
                disagreements.append(
                    f"{fact_id}.{field}: A={_canonical(a_value)} != B={_canonical(b_value)}"
                )
    agreed = [
        {"id": fact_id, **a_entries[fact_id]}
        for fact_id in sorted(a_ids & b_ids)
    ]
    return disagreements, agreed


def reconcile(
    a_path: Path,
    b_path: Path,
    output_path: Path,
    template_path: Path | None = None,
) -> list[str]:
    disagreements, entries = compare_transcriptions(a_path, b_path)
    if template_path and template_path.exists():
        _, template_entries = _load(template_path)
        _, a_entries = _load(a_path)
        for fact_id in sorted(set(template_entries) - set(a_entries)):
            disagreements.append(f"{fact_id}: missing from both transcriptions")
        for fact_id in sorted(set(a_entries) - set(template_entries)):
            disagreements.append(f"{fact_id}: not present in the gold template")
        for fact_id in sorted(set(template_entries) & set(a_entries)):
            for field in ("file", "section", "keys"):
                if _canonical(a_entries[fact_id][field]) != _canonical(template_entries[fact_id][field]):
                    disagreements.append(
                        f"{fact_id}.{field}: differs from the template source locator"
                    )
    if disagreements:
        return disagreements
    unresolved = [
        str(entry["id"]) for entry in entries
        if _unresolved(entry["value"]) or _unresolved(entry["keys"])
    ]
    if unresolved:
        return [
            f"{fact_id}: unresolved TBD/empty keys or value; both humans must transcribe it"
            for fact_id in unresolved
        ]
    payload = {
        "schema_version": 1,
        "status": "agreed",
        "transcriptions": {
            "A_sha256": hashlib.sha256(a_path.read_bytes()).hexdigest(),
            "B_sha256": hashlib.sha256(b_path.read_bytes()).hexdigest(),
        },
        "entries": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=1000),
        encoding="utf-8",
    )
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, default=DEFAULT_DIR / "gold_tables.A.yaml")
    parser.add_argument("--b", type=Path, default=DEFAULT_DIR / "gold_tables.B.yaml")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR / "gold_tables.yaml")
    parser.add_argument("--template", type=Path, default=DEFAULT_DIR / "gold_tables.yaml")
    args = parser.parse_args(argv)
    try:
        issues = reconcile(args.a, args.b, args.out, args.template)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Gold reconciliation failed: {error}", file=sys.stderr)
        return 1
    if issues:
        print(f"Gold reconciliation found {len(issues)} issue(s); no agreed file written.")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print(f"Independent transcriptions agree; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
