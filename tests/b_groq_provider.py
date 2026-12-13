from __future__ import annotations

import json

import httpx
import pytest

from ParchiAi.config import load_pricing
from ParchiAi.llm import LLMClient
from ParchiAi.ledger import TurnLedger


def test_groq_uses_official_openai_compatible_chat_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("GROQ_API_KEY", "local-test-secret")
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "model": "groq-test-model",
                "choices": [{"message": {"content": "Grounded test reply."}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            },
        )

    client = LLMClient(
        transport=httpx.MockTransport(respond),
        recordings_dir=tmp_path / "recordings",
    )
    result = client.chat(
        [{"role": "user", "content": "test"}],
        model="small",
    )

    assert result.content == "Grounded test reply."
    assert result.token_source == "provider"
    assert requests[0].url == "https://api.groq.com/openai/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer local-test-secret"
    payload = json.loads(requests[0].content)
    assert payload["model"] == "groq-test-model"
    assert all("local-test-secret" not in path.read_text(encoding="utf-8")
               for path in (tmp_path / "recordings").glob("*.json"))


def test_groq_requires_a_model_id_before_any_request(monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_SMALL_MODEL", raising=False)
    monkeypatch.delenv("GROQ_LARGE_MODEL", raising=False)
    monkeypatch.delenv("GROQ_FRONTIER_MODEL", raising=False)
    client = LLMClient(transport=httpx.MockTransport(
        lambda request: pytest.fail("should not send a request without a model ID")
    ))

    with pytest.raises(ValueError, match="A model name is required"):
        client.chat([{"role": "user", "content": "test"}], model="small")


def test_groq_uses_groq_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-secret")
    requests = []
    client = LLMClient(
        transport=httpx.MockTransport(
            lambda request: (
                requests.append(request)
                or httpx.Response(
                    200,
                    json={
                        "model": "groq-test-model",
                        "choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    },
                )
            )
        ),
        recordings_dir=tmp_path / "recordings",
    )

    result = client.chat([{"role": "user", "content": "test"}], model="small")
    assert result.content == "ok"
    assert requests[0].headers["Authorization"] == "Bearer groq-test-secret"


def test_groq_model_tokens_are_charged_in_inr_with_cached_rate(tmp_path):
    pricing = load_pricing(enforce=False)
    ledger = TurnLedger(
        "groq-cost-test",
        profile="optimized",
        policy_version="v1.0",
        db_path=tmp_path / "ledger.sqlite",
        pricing=pricing,
    )
    row = ledger.record(
        "generate",
        model="small",
        input_tokens=1000,
        output_tokens=500,
        token_source="provider",
        meta={"cached_input_tokens": 200},
    )
    expected_usd = (800 * 0.33 + 200 * 0.17 + 500 * 0.71) / 1_000_000
    assert row.cost_usd == pytest.approx(expected_usd)
    assert row.cost_inr == pytest.approx(expected_usd * 92.7024)
