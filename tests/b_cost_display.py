from __future__ import annotations

from streamlit.testing.v1 import AppTest

from ParchiAi.types import fmt_money


def test_ui_shows_groq_token_cost_partial_inr_when_total_is_unreportable(monkeypatch):
    monkeypatch.setenv("PARCHIAI_API_URL", "http://127.0.0.1:1")
    turn = {
        "answer": "A grounded answer. [03_accommodation.md §3.2]",
        "profile": "optimized",
        "placeholder_pricing": True,
        "latency_ms": 10,
        "stage_costs": [
            {
                "stage": "generate",
                "model": "small",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cost_usd": 0.000653,
                "cost_inr": 0.06053,
                "token_source": "provider",
                "meta": {},
            }
        ],
        "citations": ["03_accommodation.md §3.2"],
        "trace": {
            "route": "small",
            "model_selection": {
                "model": "groq/openai/gpt-oss-120b",
                "model_ref": "small",
            },
        },
    }
    app = AppTest.from_file("app/streamlit_app.py")
    app.session_state["active_page"] = "Conversation"
    app.session_state["last_turn"] = turn
    app.session_state["chat_messages"] = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": turn["answer"], "turn": turn},
    ]
    app.run(timeout=60)

    metrics = {metric.label: metric.value for metric in app.metric}
    assert not app.exception
    assert metrics["Groq API cost"] == fmt_money(0.06053, 0.000653)
    assert metrics["Groq API cost · this turn"] == fmt_money(0.06053, 0.000653)
    assert metrics["Groq API cost · five turns"] == fmt_money(0.06053, 0.000653)


def test_conversation_has_a_bottom_chat_composer(monkeypatch):
    monkeypatch.setenv("PARCHIAI_API_URL", "http://127.0.0.1:1")
    app = AppTest.from_file("app/streamlit_app.py").run(timeout=60)
    app.radio(key="active_page").set_value("Conversation").run(timeout=60)

    assert not app.exception
    assert len(app.get("chat_input")) == 1
    assert len(app.get("text_input")) == 0
