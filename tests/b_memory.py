import json

from ParchiAi.memory import (
    append_turn,
    clarification_question,
    create_session,
    load_session,
    maybe_resummarize,
    recent_turns,
    required_slots,
    _truncate_tokens,
    update_entities,
)


def test_entity_carry_over_merge_and_restart_survival(tmp_path):
    database = tmp_path / "sessions.sqlite"
    create_session("carry", employee_id="e-1", grade="L3", home_city="Bengaluru",
                   db_path=database)

    first = update_entities("carry", "I need a hotel in Mumbai for 2 nights.",
                            db_path=database)
    assert first["city"] == "Mumbai"
    assert first["city_tier"] == "Tier-1"
    assert first["grade"] == "L3"
    assert first["nights"] == 2
    append_turn("carry", "user", "Hotel in Mumbai for 2 nights.",
                resolved_entities=first, db_path=database)

    follow_up = update_entities("carry", "And meals?", db_path=database)
    assert follow_up["city"] == "Mumbai"
    assert follow_up["city_tier"] == "Tier-1"
    assert follow_up["grade"] == "L3"
    assert follow_up["expense_type"] == "meal"
    append_turn("carry", "user", "And meals?", resolved_entities=follow_up,
                db_path=database)

    changed = update_entities("carry", "What about Pune?",
                              profile={"grade": "L3"}, db_path=database)
    assert changed["city"] == "Pune"
    assert changed["city_tier"] == "Tier-2"
    append_turn("carry", "assistant", "Tier-2 answer.", resolved_entities=changed,
                db_path=database)
    unknown_city = update_entities("carry", "What about Mysuru?",
                                   profile={"grade": "L3"}, db_path=database)
    assert unknown_city["city"] == "Mysuru"
    assert unknown_city["city_tier"] is None

    # All operations use short-lived SQLite connections; this reload proves
    # entities and transcript survive a fresh connection/process boundary.
    restored = load_session("carry", db_path=database)
    assert restored["grade"] == "L3"
    assert restored["entities"]["city"] == "Pune"
    assert [turn["content"] for turn in recent_turns("carry", db_path=database)] == [
        "Hotel in Mumbai for 2 nights.", "And meals?", "Tier-2 answer."
    ]


def test_required_slots_emit_exactly_one_clarifying_question(tmp_path):
    database = tmp_path / "sessions.sqlite"
    create_session("clarify", grade="L2", home_city="Delhi", db_path=database)
    entities = update_entities("clarify", "How much is the hotel cap?",
                               db_path=database)
    missing = required_slots("accommodation", entities)
    question = clarification_question("accommodation", entities)
    assert missing == ["city"]
    assert question == "Which city is the business expense for?"
    assert question.count("?") == 1


def test_summary_regenerates_every_third_user_turn_and_is_capped(tmp_path):
    database = tmp_path / "sessions.sqlite"
    create_session("summary", grade="L1", home_city="Jaipur", db_path=database)
    for index in range(2):
        append_turn("summary", "user", f"message {index}", db_path=database)

    calls = []

    def summarize(transcript):
        calls.append(transcript)
        return " ".join(f"token{index}" for index in range(250))

    assert maybe_resummarize("summary", summarize, db_path=database) is None
    assert calls == []
    append_turn("summary", "user", "third user turn", db_path=database)
    summary = maybe_resummarize("summary", summarize, db_path=database)
    assert summary is not None
    capped_summary, token_count = _truncate_tokens(summary, 180)
    assert capped_summary == summary
    assert token_count <= 180
    assert len(calls) == 1
    restored = load_session("summary", db_path=database)
    assert restored["summary_token_count"] == 180
    assert restored["rolling_summary"] == summary


def test_entity_json_is_persisted(tmp_path):
    database = tmp_path / "sessions.sqlite"
    create_session("json", db_path=database)
    slots = update_entities("json", "Hotel in Pune for ₹4,500.",
                            db_path=database)
    append_turn("json", "user", "Hotel in Pune for ₹4,500.",
                resolved_entities=slots, db_path=database)
    turn = recent_turns("json", db_path=database)[0]
    assert json.loads(json.dumps(turn["resolved_entities"]))["amount_inr"] == 4500
