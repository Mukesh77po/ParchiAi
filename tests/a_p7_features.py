from ParchiAi.pipeline import _model_selection_trace


def test_smart_model_selector_exposes_selected_provider_model_and_reason(monkeypatch):
    monkeypatch.setenv("GROQ_LARGE_MODEL", "groq-large-test")
    selected = _model_selection_trace(
        "large",
        ["exception_or_override_intent", "multiple_policy_domains"],
        router_enabled=True,
        escalated=True,
    )
    assert selected["model_ref"] == "large"
    assert selected["model"] == "groq/groq-large-test"
    assert selected["escalated"] is True
    assert "exception or override question" in selected["reason"]
    assert "multiple policy areas" in selected["reason"]


def test_non_escalated_smart_model_selection_explains_default_choice(monkeypatch):
    monkeypatch.setenv("GROQ_SMALL_MODEL", "groq-small-test")
    selected = _model_selection_trace(
        "small", [], router_enabled=True, escalated=False
    )
    assert selected["model"] == "groq/groq-small-test"
    assert "No escalation signals" in selected["reason"]
