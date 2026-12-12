import inspect
import sqlite3

from scripts.check_parser import compare_gold_to_policy_facts


def test_parser_module_has_no_gold_registry_or_eval_path_dependencies():
    source = inspect.getsource(__import__("ParchiAi.policy_tables", fromlist=["x"]))
    for forbidden in ("fact_registry.yaml", "gold_tables.yaml", "data/eval"):
        assert forbidden not in source


def test_policy_fact_store_is_versioned_and_gold_comparison_lists_mismatches(tmp_path):
    # Exercise storage schema and comparison on a small synthetic row; the real
    # parser itself is exercised against Markdown in tests/a_ingest.py.
    db_path = tmp_path / "facts.sqlite"
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE policy_facts (
                file TEXT, section TEXT, topic TEXT, keys_json TEXT, value TEXT,
                unit TEXT, chunk_id TEXT, policy_version TEXT
            )
        """)
        connection.execute(
            "INSERT INTO policy_facts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("sample.md", "1.1", "hotel_cap_per_night",
             '{"city_tier":"tier_1","grade":"L3"}', "4500",
             "INR", "chunk-1", "v1.0"),
        )
    gold = {
        "status": "agreed",
        "entries": [{
            "id": "sample-cap",
            "file": "sample.md",
            "section": "1.1",
            "keys": {
                "rule": "hotel_cap_per_night",
                "city_tier": "tier_1",
                "grade": "L3",
                "unit": "INR",
            },
            "value": 4500,
        }],
    }
    mismatches, count = compare_gold_to_policy_facts(gold, db_path)
    assert mismatches == []
    assert count == 1
    gold["entries"][0]["value"] = 5000
    mismatches, _ = compare_gold_to_policy_facts(gold, db_path)
    assert len(mismatches) == 1
    assert "gold value" in mismatches[0]
