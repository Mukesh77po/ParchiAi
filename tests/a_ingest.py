from pathlib import Path

from ParchiAi.ingest import split_policy_file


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
