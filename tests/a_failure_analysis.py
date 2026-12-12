import pytest

from scripts.failure_analysis import CATEGORIES, analyze_report, classify_failure


def _item(**kwargs):
    base = {
        "id": "Q1",
        "type": "single_turn",
        "expected": {
            "type": "single_turn",
            "citation": {"file": "p.md", "section": "1.1"},
        },
        "deterministic": {"correct": False},
        "refused": False,
        "cache_hit": False,
        "trace": {
            "route": "small",
            "cache_hit": False,
            "retrieved_chunks": [{"id": "r1", "file": "p.md", "section": "1.1"}],
            "reranked_chunks": [{"id": "r1", "file": "p.md", "section": "1.1"}],
            "verify_outcome": {"passed": True},
        },
    }
    base.update(kwargs)
    return base


def test_failure_classification_prioritizes_pipeline_cause():
    assert classify_failure(_item(trace={
        "cache_hit": True, "verify_outcome": {"passed": True},
    })) == "cache_false_hit"
    assert classify_failure(_item(trace={
        "retrieved_chunks": [], "reranked_chunks": [], "verify_outcome": None,
    })) == "retrieval_miss"
    assert classify_failure(_item(trace={
        "retrieved_chunks": [{"id": "r1", "file": "p.md", "section": "1.1"}],
        "reranked_chunks": [], "verify_outcome": {"passed": True},
    })) == "rerank_drop"
    assert classify_failure(_item(refused=True, trace={
        "verify_outcome": {"passed": True},
        "retrieved_chunks": [{"id": "r1", "file": "p.md", "section": "1.1"}],
        "reranked_chunks": [{"id": "r1", "file": "p.md", "section": "1.1"}],
    })) == "false_refusal"


def test_failure_analysis_reports_all_categories_and_requires_dev():
    counts, examples = analyze_report({
        "split": "dev",
        "items": [_item(), {
            "id": "Q2", "type": "single_turn",
            "deterministic": {"correct": True},
        }],
    })
    assert tuple(counts) == CATEGORIES
    assert sum(counts.values()) == 1
    assert examples["generation_error"][0]["id"] == "Q1"
    with pytest.raises(ValueError, match="restricted to dev"):
        analyze_report({"split": "test", "items": []})
