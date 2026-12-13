from pathlib import Path

import pytest

from ParchiAi.config import find_placeholders, load_pricing, resolve_profile


def test_placeholder_pricing_requires_explicit_override(monkeypatch):
    monkeypatch.delenv("ALLOW_PLACEHOLDER_PRICING", raising=False)
    with pytest.raises(RuntimeError, match="PLACEHOLDER PRICING"):
        load_pricing()


def test_placeholder_pricing_override_is_marked(monkeypatch):
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    pricing = load_pricing()
    assert pricing["_placeholder_pricing"] is True
    assert pricing["models"]["small"]["provider"] == "groq"
    assert pricing["models"]["small"]["model"] == "openai/gpt-oss-120b"
    assert pricing["models"]["small"]["input_per_1m_tokens_usd"] == 0.33
    assert pricing["models"]["small"]["output_per_1m_tokens_usd"] == 0.71
    assert pricing["models"]["small"]["cached_input_per_1m_tokens_usd"] == 0.17
    assert pricing["models"]["small"]["account_confirmed"] is True


def test_find_placeholders_ignores_non_tbd_strings():
    assert find_placeholders({"x": 1, "y": "known", "z": "TBD"}) == ["z"]


def test_no_tier0_ablation_disables_optimized_lookup():
    assert resolve_profile("optimized")["tier0"] is True
    assert resolve_profile("optimized", disable=["no_tier0"])["tier0"] is False
