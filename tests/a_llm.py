import json

import httpx
import pytest

from ParchiAi.llm import FakeLLM, LLMClient, OfflineCallError


def test_openai_compatible_call_records_usage_and_replays(tmp_path, monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "model": "model-x",
                "choices": [{"message": {"content": "Recorded answer"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    client = LLMClient(
        "https://example.test/v1", "not-a-real-secret",
        recordings_dir=tmp_path, transport=httpx.MockTransport(respond), max_retries=1,
    )
    messages = [{"role": "user", "content": "Question"}]
    result = client.chat(messages, model="model-x")
    assert result.content == "Recorded answer"
    assert result.usage["input_tokens"] == result.usage["prompt_tokens"] == 11
    assert result.usage["output_tokens"] == result.usage["completion_tokens"] == 7
    assert result.usage["cached_input_tokens"] == 0
    assert result.token_source == "provider"
    assert len(calls) == 1

    monkeypatch.setenv("REPLAY", "1")
    replay = LLMClient("https://example.test/v1", "ignored", recordings_dir=tmp_path)
    replayed = replay.chat(messages, model="model-x")
    assert replayed.content == result.content
    assert replayed.usage == result.usage
    assert replayed.replayed is True
    recording = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "not-a-real-secret" not in recording
    assert json.loads(recording)["request_hash"]


def test_missing_provider_usage_is_flagged_as_estimated(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200,
        json={"choices": [{"message": {"content": "A short answer"}}]},
    ))
    result = LLMClient(
        "https://example.test/v1", "key", recordings_dir=tmp_path,
        transport=transport, max_retries=1,
    ).chat([{"role": "user", "content": "Ask"}], model="model-x")
    assert result.token_source == "estimated"
    assert result.usage["prompt_tokens"] > 0
    assert result.usage["completion_tokens"] > 0


def test_offline_blocks_network_and_fake_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFLINE", "1")
    monkeypatch.delenv("REPLAY", raising=False)
    client = LLMClient("https://example.test/v1", "key", recordings_dir=tmp_path)
    with pytest.raises(OfflineCallError, match="OFFLINE=1"):
        client.chat([{"role": "user", "content": "Question"}], model="model-x")
    fake = FakeLLM({"Question": "Fixture response"})
    answer = fake.chat([{"role": "user", "content": "Question"}])
    assert answer.content == "Fixture response"
    assert fake.chat([{"role": "user", "content": "Question"}]).content == answer.content


def test_anthropic_messages_adapter_normalizes_cache_and_records_request(tmp_path):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "Anthropic answer"}],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 2,
            },
        })

    client = LLMClient(
        "https://anthropic.example/v1", "test-key",
        recordings_dir=tmp_path, transport=httpx.MockTransport(respond),
        provider="anthropic", max_retries=1,
    )
    response = client.chat(
        [{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}],
        model={
            "provider": "anthropic", "model": "claude-sonnet-5-5",
            "reasoning": {"effort": "between_tools"},
        },
        max_tokens=20,
    )
    assert requests[0].url.path == "/v1/messages"
    assert requests[0].headers["x-api-key"] == "test-key"
    sent = json.loads(requests[0].content)
    assert sent["system"] == "System"
    assert sent["output_config"] == {"effort": "between_tools"}
    assert response.content == "Anthropic answer"
    assert response.token_source == "provider"
    assert response.usage["input_tokens"] == 15
    assert response.usage["output_tokens"] == 4
    assert response.usage["cached_input_tokens"] == 3
    record = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert record["request"]["provider"] == "anthropic"
    assert "test-key" not in json.dumps(record)


def test_gemini_adapter_counts_thought_tokens_and_keeps_key_out_of_recording(tmp_path):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "modelVersion": "gemini-3.8-flash",
            "candidates": [{
                "content": {"parts": [{"text": "Gemini answer"}]},
            }],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 6,
                "thoughtsTokenCount": 2,
                "cachedContentTokenCount": 5,
            },
        })

    client = LLMClient(
        "https://gemini.example/v1beta", "gemini-secret",
        recordings_dir=tmp_path, transport=httpx.MockTransport(respond),
        provider="gemini", max_retries=1,
    )
    response = client.chat(
        [{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}],
        model={
            "provider": "gemini", "model": "gemini-3.8-flash",
            "reasoning": {"thinkingLevel": "minimal"},
        },
        max_tokens=20,
    )
    assert requests[0].url.path == "/v1beta/models/gemini-3.8-flash:generateContent"
    assert requests[0].url.params["key"] == "gemini-secret"
    sent = json.loads(requests[0].content)
    assert sent["systemInstruction"]["parts"][0]["text"] == "System"
    assert sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert response.content == "Gemini answer"
    assert response.token_source == "provider"
    assert response.usage["input_tokens"] == 20
    assert response.usage["output_tokens"] == 8
    assert response.usage["cached_input_tokens"] == 5
    record_text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "gemini-secret" not in record_text
