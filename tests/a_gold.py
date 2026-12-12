import json

import yaml

from scripts.check_gold import compare_transcriptions, reconcile
from scripts.validate_eval import validate_v2_data, validate_v2_file


def _write(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def test_gold_reconciliation_lists_disagreement_and_does_not_write(tmp_path):
    a = tmp_path / "A.yaml"
    b = tmp_path / "B.yaml"
    out = tmp_path / "gold.yaml"
    first = {"entries": [{"id": "F-1", "file": "p.md", "section": "1.1",
                          "keys": {"grade": "L1"}, "value": 10}]}
    second = {"entries": [{"id": "F-1", "file": "p.md", "section": "1.1",
                           "keys": {"grade": "L1"}, "value": 11}]}
    _write(a, first)
    _write(b, second)
    disagreements, _ = compare_transcriptions(a, b)
    assert disagreements and "F-1.value" in disagreements[0]
    assert reconcile(a, b, out, template_path=None)
    assert not out.exists()


def test_gold_reconciliation_writes_only_complete_agreement(tmp_path):
    a = tmp_path / "A.yaml"
    b = tmp_path / "B.yaml"
    out = tmp_path / "gold.yaml"
    transcribed = {"entries": [{"id": "F-1", "file": "p.md", "section": "1.1",
                                "keys": {"grade": "L1"}, "value": 10}]}
    _write(a, transcribed)
    _write(b, transcribed)
    assert reconcile(a, b, out, template_path=None) == []
    result = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert result["status"] == "agreed"
    assert result["entries"][0]["value"] == 10


def test_v2_validator_sample_proves_expected_value_matches_sample_gold():
    gold = {
        "status": "agreed",
        "entries": [{
            "id": "F-1", "file": "policy.md", "section": "1.1",
            "keys": {"grade": "L1"}, "value": 10,
        }],
    }
    question = {
        "id": "S-1",
        "turns": ["Sample question?"],
        "split": "dev",
        "source_fact_ids": ["F-1"],
        "expected": {
            "type": "single_turn",
            "facts": ["F-1"],
            "gold_values": {"F-1": 10},
        },
    }
    assert validate_v2_data(
        [question], gold,
        expected_composition={"single_turn": 1},
        expected_split_composition={
            "dev": {"single_turn": 1}, "test": {},
        },
    ) == []
    question["expected"]["gold_values"]["F-1"] = 9
    errors = validate_v2_data(
        [question], gold,
        expected_composition={"single_turn": 1},
        expected_split_composition={
            "dev": {"single_turn": 1}, "test": {},
        },
    )
    assert any("does not equal gold value" in error for error in errors)


def test_v2_file_validator_passes_a_temporary_sample_gold_draft(tmp_path):
    gold_path = tmp_path / "sample_gold.yaml"
    eval_path = tmp_path / "sample_questions_v2.jsonl"
    gold_path.write_text(yaml.safe_dump({
        "status": "agreed",
        "entries": [{
            "id": "SAMPLE-1", "file": "01_general_principles.md",
            "section": "1.1", "keys": {"metric": "synthetic test value"},
            "value": 42,
        }],
    }), encoding="utf-8")
    draft = {
        "id": "SAMPLE-Q1",
        "turns": ["Synthetic validator fixture question?"],
        "profile": {"grade": "L1", "home_city": "Bengaluru"},
        "expected": {
            "type": "single_turn",
            "facts": [],
            "gold_values": {"SAMPLE-1": 42},
            "answer_contains": [],
            "citation": {"file": "01_general_principles.md", "section": "1.1"},
            "must_not_say": [],
            "paraphrase_of": None,
        },
        "split": "dev",
        "source_fact_ids": ["SAMPLE-1"],
    }
    eval_path.write_text(json.dumps(draft) + "\n", encoding="utf-8")
    errors, count, _ = validate_v2_file(
        eval_path,
        gold_path,
        expected_composition={"single_turn": 1},
        expected_split_composition={
            "dev": {"single_turn": 1},
            "test": {},
        },
    )
    assert errors == []
    assert count == 1


def test_repository_gold_file_is_a_tbd_template_covering_registry_facts():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    template = yaml.safe_load(
        (root / "data" / "eval" / "gold_tables.yaml").read_text(encoding="utf-8")
    )
    registry = yaml.safe_load(
        (root / "data" / "policies" / "fact_registry.yaml").read_text(encoding="utf-8")
    )
    entries = {entry["id"]: entry for entry in template["entries"]}
    assert template["status"] == "template"
    assert {fact["id"] for fact in registry["facts"]} <= set(entries)
    assert all(
        {"id", "file", "section", "keys", "value"} <= set(entry)
        and entry["value"] == "TBD"
        for entry in template["entries"]
    )
