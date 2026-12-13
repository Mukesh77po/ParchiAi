from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ParchiAi import cache
from ParchiAi.api import create_app


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    monkeypatch.setenv(
        "PARCHIAI_PRICING_PATH",
        str(Path("tests/b_pricing_fixture.yaml").resolve()),
    )
    monkeypatch.setenv("PARCHIAI_SESSION_DB", str(tmp_path / "sessions.sqlite"))
    monkeypatch.setenv("PARCHIAI_LEDGER_DB", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setenv("PARCHIAI_CACHE_DB", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("PARCHIAI_CACHE_BACKEND", "sqlite")
    monkeypatch.setenv("STAGES", "fake")
    cache.reset_cache()
    yield tmp_path
    cache.reset_cache()


def test_chat_shadow_session_ledger_and_health_endpoints(api_env):
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["placeholder_pricing"] is True
        assert health["pricing_notice"] == "PLACEHOLDER PRICING — NOT REPORTABLE"

        response = client.post(
            "/chat",
            json={
                "session_id": "api-session",
                "message": "What is the hotel cap for L3 in Mumbai?",
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "optimized",
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert result["session_id"] == "api-session"
        assert "₹7,000" in result["answer"]
        assert result["total_cost_inr"] > 0

        before = client.get("/session/api-session").json()
        assert before["turn_count"] == 1
        assert before["entities"]["city"] == "Mumbai"

        shadow = client.post(
            "/shadow",
            json={
                "session_id": "api-session",
                "message": "What is the hotel cap for L3 in Mumbai?",
                "profile": "optimized",
            },
        )
        assert shadow.status_code == 200
        assert shadow.json()["shadow"] is True
        assert shadow.json()["profile"] == "baseline"
        assert shadow.json()["total_cost_inr"] > 0

        after = client.get("/session/api-session").json()
        assert after["turn_count"] == before["turn_count"]
        assert len(after["recent_turns"]) == len(before["recent_turns"])

        summary = client.get("/ledger/summary").json()
        assert summary["stages"]
        assert all("cost_display" in row for row in summary["stages"])
        assert "₹" in summary["total_cost_display"]


def test_health_reports_groq_configuration_without_exposing_secret(api_env, monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "health-test-secret")
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
    assert health["provider"] == "groq"
    assert health["provider_label"] == "Groq"
    assert health["provider_ready"] is True
    assert "health-test-secret" not in str(health)


def test_model_discovery_route_returns_configured_groq_models_without_secret(api_env, monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "models-test-secret")
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    with TestClient(create_app()) as client:
        response = client.get("/v1/models")
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list"
    assert [item["id"] for item in payload["data"]] == ["groq-test-model"]
    assert "models-test-secret" not in response.text


def test_ledger_usage_returns_groq_token_cost_without_transcript(api_env, monkeypatch):
    monkeypatch.setenv("PARCHIAI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    monkeypatch.setenv("GROQ_SMALL_MODEL", "groq-small-live-model")
    session_id = "groq-usage-aggregate"
    with TestClient(create_app()) as client:
        result = client.post(
            "/chat",
            json={
                "session_id": session_id,
                "message": "Can I claim meals on a partial travel day?",
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "optimized",
            },
        )
        assert result.status_code == 200
        with sqlite3.connect(api_env / "ledger.sqlite") as connection:
            turn_id = connection.execute(
                "SELECT turn_id FROM ledger WHERE session_id=? AND stage='turn_summary'",
                (session_id,),
            ).fetchone()[0]
            connection.execute(
                """UPDATE ledger SET model='small', input_tokens=1000,
                          output_tokens=500, units=1500, unit_name='tokens',
                          cost_usd=0.000653, cost_inr=0.06053,
                          token_source='provider'
                   WHERE session_id=? AND turn_id=? AND stage='generate' AND shadow=0""",
                (session_id, turn_id),
            )
        usage_response = client.get("/ledger/usage")

    assert usage_response.status_code == 200
    usage = usage_response.json()
    assert usage["model"] == "groq-test-model"
    assert len(usage["turns"]) == 1
    turn = usage["turns"][0]
    assert turn["groq_model_calls"] == 1
    assert turn["models"] == ["groq-small-live-model"]
    assert turn["model_usage"][0]["model"] == "groq-small-live-model"
    assert turn["input_tokens"] == 1000
    assert turn["output_tokens"] == 500
    assert turn["groq_token_cost_inr"] == pytest.approx(0.06053)
    assert turn["token_cost_reportable"] is True
    assert turn["model_usage"][0]["cost_inr"] == pytest.approx(0.06053)
    assert turn["model_usage"][0]["cost_reportable"] is True
    assert "session_id" not in turn
    assert "message" not in turn
    assert "partial travel day" not in usage_response.text

    with sqlite3.connect(api_env / "ledger.sqlite") as connection:
        connection.execute(
            """UPDATE ledger SET cost_usd=0, cost_inr=0
               WHERE session_id=? AND stage='generate' AND shadow=0""",
            (session_id,),
        )
    unpriced_turn = TestClient(create_app()).get("/ledger/usage").json()["turns"][0]
    assert unpriced_turn["input_tokens"] == 1000
    assert unpriced_turn["groq_token_cost_inr"] is None
    assert unpriced_turn["token_cost_reportable"] is False
    assert unpriced_turn["model_usage"][0]["cost_inr"] is None


def test_startup_refuses_placeholder_prices_without_override(monkeypatch):
    monkeypatch.delenv("ALLOW_PLACEHOLDER_PRICING", raising=False)
    monkeypatch.delenv("PARCHIAI_PRICING_PATH", raising=False)
    with pytest.raises(RuntimeError, match="PLACEHOLDER PRICING"):
        with TestClient(create_app()):
            pass


def test_shadow_rejects_same_profile_and_missing_session(api_env):
    with TestClient(create_app()) as client:
        same = client.post(
            "/shadow",
            json={
                "session_id": "missing",
                "message": "test",
                "profile": "optimized",
                "shadow_profile": "optimized",
            },
        )
        assert same.status_code == 404


def test_profile_environment_selects_default_stack(api_env, monkeypatch):
    monkeypatch.setenv("PROFILE", "baseline")
    with TestClient(create_app()) as client:
        response = client.post(
            "/chat",
            json={
                "session_id": "profile-env",
                "message": "What is the hotel cap for L3 in Mumbai?",
                "grade": "L3",
                "home_city": "Bengaluru",
            },
        )
    assert response.status_code == 200
    assert response.json()["profile"] == "baseline"


def test_chat_masks_pii_before_session_persistence_and_rejects_oversize(api_env):
    with TestClient(create_app()) as client:
        response = client.post(
            "/chat",
            json={
                "session_id": "pii-api-session",
                "message": (
                    "What is the hotel cap for L3 in Mumbai? "
                    "Email anna.user@example.test and phone 9876543210."
                ),
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "optimized",
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert result["trace"]["pii_masked"] is True
        assert {"EMAIL", "MOBILE"} <= set(result["trace"]["pii_types"])

        session = client.get("/session/pii-api-session").json()
        stored_text = " ".join(
            turn["content"] for turn in session["recent_turns"]
        )
        assert "anna.user@example.test" not in stored_text
        assert "9876543210" not in stored_text
        assert "[MASKED_EMAIL]" in stored_text
        assert "[MASKED_MOBILE]" in stored_text

        oversized = client.post(
            "/chat",
            json={"session_id": "too-long", "message": "x" * 1001},
        )
        assert oversized.status_code == 422


def test_chat_includes_trust_evidence_and_model_selection_explanation(api_env):
    with TestClient(create_app()) as client:
        response = client.post(
            "/chat",
            json={
                "session_id": "trust-mode-session",
                "message": "What is the hotel cap for L3 in Mumbai?",
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "baseline",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        trust = payload["trace"]["trust_evidence"]
        assert trust["verification_status"] == "passed"
        assert trust["evidence"]
        proof = trust["evidence"][0]
        assert proof["document"] == "03_accommodation.md"
        assert proof["section"] == "3.2"
        assert "₹7,000" in proof["supporting_sentence"]
        selected = payload["trace"]["model_selection"]
        assert selected["model"]
        assert selected["reason"]


def test_greeting_is_friendly_and_skips_policy_retrieval(api_env):
    with TestClient(create_app()) as client:
        response = client.post(
            "/chat",
            json={
                "session_id": "hello-session",
                "message": "hello, hello",
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "optimized",
            },
        )
    assert response.status_code == 200
    result = response.json()
    assert result["answer"].startswith("Hello!")
    assert "I can help with reimbursement policies" in result["answer"]
    assert "hello, hello" not in result["answer"].casefold()
    assert "Policy version used:" not in result["answer"]
    assert result["citations"] == []
    assert result["trace"]["route"] == "smalltalk"
    assert result["trace"]["trust_evidence"]["verification_status"] == "not_applicable"
    assert result["trace"]["model_selection"]["model_ref"] is None
    skipped = {
        row["stage"]: row["meta"]
        for row in result["stage_costs"]
        if row.get("meta", {}).get("skipped")
    }
    assert skipped["retrieve"]["reason"] == "not_applicable_to_turn"
    assert skipped["generate"]["reason"] == "not_applicable_to_turn"
    cache_rows = [row for row in result["stage_costs"] if row["stage"] == "cache_lookup"]
    assert any(row["meta"].get("bypassed") == "smalltalk" for row in cache_rows)


def test_real_stage_api_startup_warms_local_models(api_env, monkeypatch):
    from ParchiAi import llm, rerank

    monkeypatch.setenv("STAGES", "real")
    calls = []
    monkeypatch.setattr(
        llm, "warm_embedding_model",
        lambda: calls.append("embedding") or {"loaded": True},
    )
    monkeypatch.setattr(
        rerank, "warm_reranker",
        lambda: calls.append("reranker") or {"loaded": True},
    )
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
    assert calls == ["embedding", "reranker"]
    assert health["warmup"] == {
        "embedding": {"loaded": True},
        "reranker": {"loaded": True},
    }
