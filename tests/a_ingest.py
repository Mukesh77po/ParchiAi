from pathlib import Path
import shutil
import sqlite3

from ParchiAi.ingest import ingest, split_policy_file
from ParchiAi.policy_tables import (
    build_policy_facts,
    lookup_policy_fact,
    parse_policy_chunks,
)


def test_fixture_sections_have_required_metadata():
    policy = Path("tests/fixtures/mini_policies/01_travel.md")
    chunks = split_policy_file(policy, policy_version="v1.0")
    assert len(chunks) == 3
    for chunk in chunks:
        assert set(chunk.metadata) == {
            "policy_version", "doc_id", "file", "section_number", "heading_path",
            "effective_date", "char_start", "char_end", "content_hash",
        }
        assert chunk.metadata["policy_version"] == "v1.0"
        assert chunk.metadata["effective_date"] == "2026-01-01"
        assert len(chunk.metadata["content_hash"]) == 64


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


def test_incremental_update_reembeds_only_changed_chunks_and_is_idempotent(
    tmp_path, monkeypatch
):
    import ParchiAi.ingest as ingestion
    from ParchiAi.policy_tables import lookup_policy_fact

    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    policies = tmp_path / "policies"
    policies.mkdir()
    for name in (
        "CHANGELOG.md", "03_accommodation.md", "04_meals.md",
    ):
        shutil.copy2(Path("data/policies/v1.0") / name, policies / name)

    embedding_calls = []

    def fake_embed(texts):
        embedding_calls.extend(texts)
        return [[float(len(text) % 19), 1.0, 0.25] for text in texts]

    monkeypatch.setattr(ingestion, "embed", fake_embed)
    index = tmp_path / "chroma"
    facts = tmp_path / "facts.sqlite"
    ingestion.ingest(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        policy_facts_db_path=facts,
        cost_output_path=tmp_path / "initial_cost.json",
    )
    client = ingestion.chromadb.PersistentClient(path=str(index))
    collection = client.get_collection("policies_v1_0")
    before = collection.get(include=["metadatas", "embeddings"])
    unrelated_index = next(
        index for index, metadata in enumerate(before["metadatas"])
        if metadata["file"] == "04_meals.md"
    )
    unrelated_id = before["ids"][unrelated_index]
    unrelated_vector = list(before["embeddings"][unrelated_index])

    hotel_path = policies / "03_accommodation.md"
    hotel_text = hotel_path.read_text(encoding="utf-8")
    assert hotel_text.count("₹7,000 for L3") == 1
    hotel_path.write_text(
        hotel_text.replace("₹7,000 for L3", "₹7,100 for L3"),
        encoding="utf-8",
    )

    embedding_calls.clear()
    first_update = ingestion.update_index(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        policy_facts_db_path=facts,
        cost_output_path=tmp_path / "update_cost.json",
    )
    assert first_update["chunks_reembedded"] == len(embedding_calls)
    assert first_update["chunks_changed"] == 1
    assert first_update["chunks_unchanged"] > 1
    assert first_update["chunk_count"] == first_update["chunks_total"]
    hotel_change = next(
        change for change in first_update["rule_changes"]
        if change["document"] == "03_accommodation.md"
        and change["section"] == "3.2"
    )
    assert hotel_change["change_type"] == "modified"
    assert "₹7,000 for L3" in hotel_change["previous_text"]
    assert "₹7,100 for L3" in hotel_change["updated_text"]
    assert any(line.startswith("-") and "₹7,000" in line for line in hotel_change["diff"])
    assert any(line.startswith("+") and "₹7,100" in line for line in hotel_change["diff"])
    after = collection.get(include=["metadatas", "embeddings"])
    after_position = after["ids"].index(unrelated_id)
    assert list(after["embeddings"][after_position]) == unrelated_vector

    hotel_fact = lookup_policy_fact(
        "hotel_cap_per_night",
        {"city_tier": "tier_1", "grade": "L3"},
        "v1.0",
        db_path=facts,
    )
    meal_fact = lookup_policy_fact(
        "meal_per_diem",
        {"city_tier": "tier_1", "grade": "L3"},
        "v1.0",
        db_path=facts,
    )
    assert hotel_fact["value"] == "7100"
    assert meal_fact["value"] == "1600"

    embedding_calls.clear()
    second_update = ingestion.update_index(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        policy_facts_db_path=facts,
        cost_output_path=tmp_path / "update_cost_second.json",
    )
    assert second_update["chunks_reembedded"] == 0
    assert second_update["chunks_changed"] == 0
    assert second_update["chunks_added"] == 0
    assert second_update["chunks_removed"] == 0
    assert embedding_calls == []
    client.close()


def test_incremental_update_bumps_changelog_and_reuses_old_version_vectors(tmp_path):
    from ParchiAi.ingest import ingest, update_index

    policies = tmp_path / "policies"
    policies.mkdir()
    shutil.copy2("data/policies/v1.0/CHANGELOG.md", policies / "CHANGELOG.md")
    shutil.copy2(
        "data/policies/v1.0/03_accommodation.md",
        policies / "03_accommodation.md",
    )
    index = tmp_path / "chroma"
    facts = tmp_path / "facts.sqlite"
    ingest(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        policy_facts_db_path=facts,
        cost_output_path=tmp_path / "initial_cost.json",
    )
    hotel_path = policies / "03_accommodation.md"
    hotel_path.write_text(
        hotel_path.read_text(encoding="utf-8").replace(
            "₹7,000 for L3", "₹7,100 for L3"
        ),
        encoding="utf-8",
    )

    update = update_index(
        policies,
        persist_dir=index,
        policy_version="v1.1",
        source_policy_version="v1.0",
        policy_facts_db_path=facts,
        cost_output_path=tmp_path / "update_cost.json",
    )
    assert update["changelog_updated"] is True
    assert update["chunks_reembedded"] < update["chunks_total"]
    assert update["chunks_reused"] > 0
    changelog = (policies / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Policy version v1.1" in changelog
    assert "03_accommodation.md §3.2" in changelog
    fact = lookup_policy_fact(
        "hotel_cap_per_night",
        {"city_tier": "tier_1", "grade": "L3"},
        "v1.1",
        db_path=facts,
    )
    assert fact["value"] == "7100"


def test_incremental_update_deletes_removed_and_embeds_added_chunks(tmp_path, monkeypatch):
    import json
    import ParchiAi.ingest as ingestion

    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "CHANGELOG.md").write_text(
        "# Policy Changelog\n\n## Policy version v1.0\n\nEffective date: 2026-01-01\n",
        encoding="utf-8",
    )
    policy_path = policies / "policy.md"
    policy_path.write_text(
        "# Policy\n\n"
        "## 1.1 Stable section\n\nThis source section remains unchanged.\n\n"
        "## 1.2 Removed section\n\nThis section will be removed.\n",
        encoding="utf-8",
    )
    embedding_calls = []

    def fake_embed(texts):
        embedding_calls.extend(texts)
        return [[float(len(text) % 13), 1.0] for text in texts]

    monkeypatch.setattr(ingestion, "embed", fake_embed)
    index = tmp_path / "chroma"
    ingestion.ingest(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        cost_output_path=tmp_path / "initial_cost.json",
    )
    client = ingestion.chromadb.PersistentClient(path=str(index))
    collection = client.get_collection("policies_v1_0")
    before = collection.get(include=["metadatas"])
    removed_id = next(
        chunk_id for chunk_id, metadata in zip(before["ids"], before["metadatas"])
        if metadata["section_number"] == "1.2"
    )

    policy_path.write_text(
        "# Policy\n\n"
        "## 1.1 Stable section\n\nThis source section remains unchanged.\n\n"
        "## 1.3 Added section\n\nThis is a new policy section.\n",
        encoding="utf-8",
    )
    embedding_calls.clear()
    report = ingestion.update_index(
        policies,
        persist_dir=index,
        policy_version="v1.0",
        cost_output_path=tmp_path / "update_cost.json",
    )
    after = collection.get(include=["metadatas"])
    assert removed_id not in after["ids"]
    assert report["chunks_removed"] == 1
    assert report["chunks_added"] == 1
    assert report["chunks_reembedded"] == 1
    assert len(embedding_calls) == 1
    assert report["chunk_count"] == report["chunks_total"]
    artifact = json.loads((tmp_path / "update_cost.json").read_text(encoding="utf-8"))
    assert artifact["chunks_reembedded"] == 1
    assert "cost_display" in artifact
    client.close()


def test_policy_table_parser_does_not_reference_gold_or_eval_inputs():
    source = Path("src/ParchiAi/policy_tables.py").read_text(encoding="utf-8").casefold()
    for forbidden in ("fact_registry.yaml", "gold_tables.yaml", "data/eval"):
        assert forbidden not in source
