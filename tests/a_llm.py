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
    assert result.usage == {"prompt_tokens": 11, "completion_tokens": 7}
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
