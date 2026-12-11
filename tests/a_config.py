from pathlib import Path

import pytest

from ParchiAi.config import find_placeholders, load_pricing


def test_placeholder_pricing_requires_explicit_override(monkeypatch):
    monkeypatch.delenv("ALLOW_PLACEHOLDER_PRICING", raising=False)
    with pytest.raises(RuntimeError, match="PLACEHOLDER PRICING"):
        load_pricing()


def test_placeholder_pricing_override_is_marked(monkeypatch):
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    pricing = load_pricing()
    assert pricing["_placeholder_pricing"] is True
    assert "models.small.model" in pricing["_placeholder_paths"]


def test_find_placeholders_ignores_non_tbd_strings():
    assert find_placeholders({"x": 1, "y": "known", "z": "TBD"}) == ["z"]
