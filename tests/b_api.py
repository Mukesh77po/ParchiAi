from __future__ import annotations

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
