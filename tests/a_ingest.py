from pathlib import Path
import shutil
import sqlite3

from ParchiAi.ingest import ingest, split_policy_file
from ParchiAi.policy_tables import build_policy_facts, parse_policy_chunks


def test_fixture_sections_have_required_metadata():
    policy = Path("tests/fixtures/mini_policies/01_travel.md")
    chunks = split_policy_file(policy, policy_version="v1.0")
    assert len(chunks) == 3
    for chunk in chunks:
        assert set(chunk.metadata) == {
            "policy_version", "doc_id", "file", "section_number", "heading_path",
            "effective_date", "char_start", "char_end",
        }
        assert chunk.metadata["policy_version"] == "v1.0"
        assert chunk.metadata["effective_date"] == "2026-01-01"


def test_chunking_never_splits_a_table_row(tmp_path):
    path = tmp_path / "table.md"
    path.write_text(
        "# Policy\n\n## 1.1 Table\n\n| grade | cap |\n|---|---|\n| L1 | ₹4,500 |\n"
        + "\n".join(f"extra words on line {index}" for index in range(90)),
        encoding="utf-8",
    )
    chunks = split_policy_file(path, max_tokens=15, overlap_tokens=3)
    table_chunks = [chunk.text for chunk in chunks if "| grade | cap |" in chunk.text]
    assert table_chunks
    assert any("| L1 | ₹4,500 |" in text for text in table_chunks)
    assert all("| L1 | ₹4,500 |" in text for text in table_chunks if "| grade | cap |" in text)
    facts = parse_policy_chunks(chunks)
    assert any(
        fact["topic"] == "cap"
        and fact["keys_json"] == '{"grade":"L1"}'
        and fact["value"] == "4500"
        for fact in facts
    )


def test_policy_fact_parser_extracts_grade_tier_values_and_chunk_ids():
    chunks = split_policy_file(
        Path("data/policies/v1.0/03_accommodation.md"),
        policy_version="v1.0",
    )
    facts = parse_policy_chunks(chunks)
    row = next(
        fact for fact in facts
        if fact["topic"] == "hotel_cap_per_night"
        and fact["keys_json"] == '{"city_tier":"tier_1","grade":"L3"}'
    )
    assert row["value"] == "7000"
    assert row["unit"] == "INR"
    assert row["chunk_id"]
    assert row["file"] == "03_accommodation.md"
    assert row["section"] == "3.2"


def test_policy_facts_are_built_as_part_of_ingestion(tmp_path, monkeypatch):
    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    policies = tmp_path / "policies"
    policies.mkdir()
    shutil.copy2("data/policies/v1.0/03_accommodation.md", policies)
    report = ingest(
        policies,
        persist_dir=tmp_path / "chroma",
        policy_version="test-policy",
        policy_facts_db_path=tmp_path / "facts.sqlite",
        cost_output_path=tmp_path / "ingestion.json",
    )
    assert report["policy_fact_count"] == 12
    with sqlite3.connect(tmp_path / "facts.sqlite") as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM policy_facts WHERE policy_version='test-policy'"
        ).fetchone()[0]
    assert count == report["policy_fact_count"]


def test_policy_table_parser_does_not_reference_gold_or_eval_inputs():
    source = Path("src/ParchiAi/policy_tables.py").read_text(encoding="utf-8").casefold()
    for forbidden in ("fact_registry.yaml", "gold_tables.yaml", "data/eval"):
        assert forbidden not in source
