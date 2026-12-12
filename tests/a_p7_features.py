from ParchiAi.pipeline import _model_selection_trace


def test_smart_model_selector_exposes_selected_provider_model_and_reason():
    selected = _model_selection_trace(
        "large",
        ["exception_or_override_intent", "multiple_policy_domains"],
        router_enabled=True,
        escalated=True,
    )
    assert selected["model_ref"] == "large"
    assert selected["model"] == "anthropic/claude-sonnet-5-5"
    assert selected["escalated"] is True
    assert "exception or override question" in selected["reason"]
    assert "multiple policy areas" in selected["reason"]


def test_non_escalated_smart_model_selection_explains_default_choice():
    selected = _model_selection_trace(
        "small", [], router_enabled=True, escalated=False
    )
    assert selected["model"] == "anthropic/claude-haiku-5-5"
    assert "No escalation signals" in selected["reason"]
