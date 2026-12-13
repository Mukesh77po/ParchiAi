"""OWNER: B — SQLite-backed conversational state and rule-based entity slots."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "out" / "sessions.sqlite"
CITY_TIERS_PATH = ROOT / "data" / "policies" / "v1.0" / "city_tiers.yaml"
ENTITY_SLOTS = (
    "expense_type", "city", "city_tier", "amount_inr", "nights",
    "travel_mode", "dates", "grade", "dependents", "vendor", "purpose",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL,
    grade TEXT NOT NULL,
    home_city TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    rolling_summary TEXT NOT NULL DEFAULT '',
    summary_token_count INTEGER NOT NULL DEFAULT 0,
    turn_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    resolved_entities_json TEXT NOT NULL DEFAULT '{}',
    retrieved_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    answer_json TEXT,
    cost_inr REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_session_index
    ON turns(session_id, turn_index, created_at);
"""


def _connect(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(_SCHEMA)
    return connection


@contextmanager
def _database(db_path: str | Path = DB_PATH):
    """Open a short-lived SQLite connection and always close it."""
    connection = _connect(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_session(
    session_id: str | None = None,
    employee_id: str = "demo-employee",
    grade: str = "L2",
    home_city: str = "Bengaluru",
    policy_version: str = "v1.0",
    db_path: str | Path = DB_PATH,
) -> dict[str, Any]:
    """Create and persist a session; repeated IDs return the existing session."""
    session_id = session_id or str(uuid.uuid4())
    now = _now()
    with _database(db_path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO sessions
               (session_id, employee_id, grade, home_city, created_at, last_seen,
                policy_version, rolling_summary, summary_token_count, turn_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, '', 0, 0)""",
            (session_id, employee_id, grade.upper(), home_city, now, now, policy_version),
        )
        row = connection.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    result = _row_dict(row)
    if result is None:
        raise RuntimeError("Session creation failed")
    result["entities"] = _latest_entities(session_id, db_path)
    return result


def load_session(
    session_id: str,
    db_path: str | Path = DB_PATH,
    *,
    touch: bool = True,
) -> dict[str, Any] | None:
    """Load a session and reconstruct its latest persisted entity slots."""
    with _database(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        if touch:
            connection.execute(
                "UPDATE sessions SET last_seen = ? WHERE session_id = ?", (_now(), session_id)
            )
    result = _row_dict(row)
    result["entities"] = _latest_entities(session_id, db_path)
    return result


def set_policy_version(
    session_id: str,
    policy_version: str,
    db_path: str | Path = DB_PATH,
) -> None:
    """Move a normal conversation onto the active policy version."""
    with _database(db_path) as connection:
        connection.execute(
            "UPDATE sessions SET policy_version=? WHERE session_id=?",
            (str(policy_version), session_id),
        )


def _city_map() -> dict[str, str]:
    try:
        data = yaml.safe_load(CITY_TIERS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    result: dict[str, str] = {}
    for tier, cities in (data.get("tiers") or {}).items():
        tier_name = tier.replace("_", "-").title()
        for city in cities or []:
            result[str(city).casefold()] = tier_name
    return result


def _latest_entities(session_id: str, db_path: str | Path) -> dict[str, Any]:
    with _database(db_path) as connection:
        rows = connection.execute(
            """SELECT resolved_entities_json FROM turns
               WHERE session_id = ? ORDER BY turn_index DESC, created_at DESC""",
            (session_id,),
        ).fetchall()
    for row in rows:
        try:
            entities = json.loads(row["resolved_entities_json"] or "{}")
        except json.JSONDecodeError:
            continue
        if entities:
            return {slot: entities.get(slot) for slot in ENTITY_SLOTS}
    return {slot: None for slot in ENTITY_SLOTS}


def extract_entities(message: str) -> dict[str, Any]:
    """Extract only explicit, rule-based slots; unset values remain None."""
    result: dict[str, Any] = {slot: None for slot in ENTITY_SLOTS}
    city_map = _city_map()
    for city in sorted(city_map, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(city)}(?!\w)", message, re.IGNORECASE):
            display = next(
                (name for name in _all_cities() if name.casefold() == city), city.title()
            )
            result["city"] = display
            result["city_tier"] = city_map[city]
            break
    if result["city"] is None and result["city_tier"] is None:
        explicit_tier = re.search(r"\btier[- ]?([123])\b", message, re.IGNORECASE)
        if explicit_tier:
            result["city_tier"] = f"Tier-{explicit_tier.group(1)}"
    if result["city"] is None:
        unknown_city = re.search(
            r"\b(?:in|to|from|about|city is|city of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            message,
        )
        if unknown_city and unknown_city.group(1).casefold() not in {
            "the office", "my office", "the client", "the hotel", "the airport",
        }:
            result["city"] = unknown_city.group(1)

    amount = re.search(
        r"(?:₹|rs\.?\s*|inr\s*)(\d[\d,]*(?:\.\d{1,2})?)",
        message,
        re.IGNORECASE,
    )
    if amount:
        result["amount_inr"] = float(amount.group(1).replace(",", ""))
        if result["amount_inr"].is_integer():
            result["amount_inr"] = int(result["amount_inr"])
    nights = re.search(r"\b(\d+)\s*nights?\b", message, re.IGNORECASE)
    if nights:
        result["nights"] = int(nights.group(1))

    lowered = message.casefold()
    intent_patterns = (
        ("accommodation", r"\b(hotel|accommodation|lodging|room|stay|nightly)\b"),
        ("meal", r"\b(meals?|food|dinner|lunch|breakfast|per[\s-]?diem)\b"),
        ("medical", r"\b(medical|opd|dental|vision|prescription)\b"),
        ("learning", r"\b(certification|course|learning|training)\b"),
        ("relocation", r"\b(relocation|moving|move to)\b"),
        ("local_conveyance", r"\b(commute|client.site|bike|kilometre|kilometer|taxi|cab)\b"),
        ("travel", r"\b(flight|airfare|travel|airport|train)\b"),
        ("remote_work", r"\b(internet|remote.work|phone allowance|furniture)\b"),
    )
    for kind, pattern in intent_patterns:
        if re.search(pattern, lowered):
            result["expense_type"] = kind
            break

    if re.search(r"\b(bike|motorcycle|two.wheeler|scooter)\b", lowered):
        result["travel_mode"] = "bike"
    elif re.search(r"\b(taxi|cab|ride.hail)\b", lowered):
        result["travel_mode"] = "taxi"
    elif re.search(r"\b(flight|airfare|airplane)\b", lowered):
        result["travel_mode"] = "flight"
    elif re.search(r"\b(train|metro|bus)\b", lowered):
        result["travel_mode"] = "public_transport"
    elif re.search(r"\b(car|drive|driving)\b", lowered):
        result["travel_mode"] = "car"

    dependent_values = [
        word for word in ("spouse", "child", "children", "parent", "parents")
        if re.search(rf"\b{word}\b", lowered)
    ]
    if dependent_values:
        result["dependents"] = sorted(set(dependent_values))
    vendor = re.search(r"\b(?:at|from|with)\s+([A-Z][\w&.-]+(?:\s+[A-Z][\w&.-]+){0,2})", message)
    if vendor:
        result["vendor"] = vendor.group(1).strip()
    date = re.search(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
        r"today|tomorrow|this weekend|next week)\b",
        message,
        re.IGNORECASE,
    )
    if date:
        result["dates"] = date.group(0)
    purpose = re.search(r"\b(?:for|because of)\s+(?:my\s+)?(.+?)(?:[?.!]|$)", message, re.IGNORECASE)
    if purpose and len(purpose.group(1).split()) <= 10:
        result["purpose"] = purpose.group(1).strip()
    return result


def _all_cities() -> list[str]:
    try:
        data = yaml.safe_load(CITY_TIERS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    return [str(city) for cities in (data.get("tiers") or {}).values() for city in cities or []]


def update_entities(
    session_id: str,
    message: str,
    profile: dict[str, Any] | None = None,
    db_path: str | Path = DB_PATH,
    *,
    touch: bool = True,
) -> dict[str, Any]:
    """Merge explicit message slots with the latest persisted session slots.

    Null/absent extraction never erases prior context. The employee profile is
    authoritative for grade and home city; a destination city in the message
    remains the trip city.
    """
    session = load_session(session_id, db_path, touch=touch)
    if session is None:
        raise KeyError(f"Unknown session: {session_id}")
    merged = {slot: None for slot in ENTITY_SLOTS}
    merged.update(session.get("entities") or {})
    extracted = extract_entities(message)
    for slot, value in extracted.items():
        if value is not None:
            merged[slot] = value
    if extracted.get("city") is not None:
        # An explicit but unlisted city has no tier; clear the old tier rather
        # than accidentally applying the previous city's cap.
        merged["city_tier"] = extracted.get("city_tier")
    profile = profile or {}
    profile_grade = profile.get("grade") or session.get("grade")
    if profile_grade:
        merged["grade"] = str(profile_grade).upper()
    return merged


_REQUIRED_SLOTS = {
    "accommodation": ("city", "grade"),
    "hotel": ("city", "grade"),
    "meal": ("city", "grade"),
    "meals": ("city", "grade"),
    "travel": ("city", "dates"),
    "flight": ("city", "dates"),
    "local_conveyance": ("travel_mode", "purpose"),
    "conveyance": ("travel_mode", "purpose"),
    "medical": ("expense_type", "dependents"),
    "relocation": ("city", "dates"),
}


def required_slots(intent: str, entities: dict[str, Any] | None = None) -> list[str]:
    """Return missing slots for an intent, in deterministic clarification order."""
    key = str(intent or "").casefold().replace(" ", "_")
    required = _REQUIRED_SLOTS.get(key, ())
    entities = entities or {}
    missing = []
    for slot in required:
        if (
            slot == "city"
            and key in {"accommodation", "hotel", "meal", "meals"}
            and entities.get("city_tier") not in (None, "", [])
        ):
            continue
        if entities.get(slot) in (None, "", []):
            missing.append(slot)
    return missing


def clarification_question(intent: str, entities: dict[str, Any] | None = None) -> str | None:
    """Return exactly one short question for the first missing required slot."""
    missing = required_slots(intent, entities)
    if not missing:
        return None
    questions = {
        "city": "Which city is the business expense for?",
        "grade": "What is the employee grade?",
        "dates": "What are the relevant travel or expense dates?",
        "travel_mode": "What travel mode did you use?",
        "purpose": "What was the business purpose?",
        "dependents": "Is this expense for you or an eligible dependent?",
        "expense_type": "What type of medical expense is this?",
    }
    return questions[missing[0]]


def append_turn(
    session_id: str,
    role: str,
    content: str,
    turn_index: int | None = None,
    resolved_entities: dict[str, Any] | None = None,
    retrieved_chunk_ids: list[str] | None = None,
    answer: dict[str, Any] | str | None = None,
    cost_inr: float | None = None,
    db_path: str | Path = DB_PATH,
) -> dict[str, Any]:
    """Persist one transcript row and update session activity/turn count."""
    role = role.casefold()
    if role not in {"user", "assistant", "system"}:
        raise ValueError("role must be user, assistant, or system")
    now = _now()
    turn_id = str(uuid.uuid4())
    entity_json = json.dumps(resolved_entities or {}, ensure_ascii=False, sort_keys=True)
    chunks_json = json.dumps(retrieved_chunk_ids or [], ensure_ascii=False)
    answer_json = (
        json.dumps(answer, ensure_ascii=False, sort_keys=True)
        if answer is not None else None
    )
    with _database(db_path) as connection:
        exists = connection.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if exists is None:
            raise KeyError(f"Unknown session: {session_id}")
        if turn_index is None:
            previous = connection.execute(
                "SELECT COALESCE(MAX(turn_index), 0) FROM turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            turn_index = int(previous) + 1
        connection.execute(
            """INSERT INTO turns
               (turn_id, session_id, turn_index, role, content, resolved_entities_json,
                retrieved_chunk_ids_json, answer_json, cost_inr, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (turn_id, session_id, turn_index, role, content, entity_json, chunks_json,
             answer_json, cost_inr, now),
        )
        if role == "user":
            connection.execute(
                """UPDATE sessions SET last_seen = ?, turn_count = turn_count + 1
                   WHERE session_id = ?""",
                (now, session_id),
            )
        else:
            connection.execute(
                "UPDATE sessions SET last_seen = ? WHERE session_id = ?",
                (now, session_id),
            )
    return {
        "turn_id": turn_id,
        "session_id": session_id,
        "turn_index": turn_index,
        "role": role,
        "content": content,
        "resolved_entities": resolved_entities or {},
        "retrieved_chunk_ids": retrieved_chunk_ids or [],
        "answer": answer,
        "cost_inr": cost_inr,
        "created_at": now,
    }


def recent_turns(
    session_id: str, limit: int = 6, db_path: str | Path = DB_PATH
) -> list[dict[str, Any]]:
    """Return the most recent transcript rows in chronological order."""
    if limit <= 0:
        return []
    with _database(db_path) as connection:
        rows = connection.execute(
            """SELECT * FROM (
                   SELECT * FROM turns WHERE session_id = ?
                   ORDER BY turn_index DESC, created_at DESC LIMIT ?
               ) ORDER BY turn_index ASC, created_at ASC""",
            (session_id, limit),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for source, target, fallback in (
            ("resolved_entities_json", "resolved_entities", {}),
            ("retrieved_chunk_ids_json", "retrieved_chunk_ids", []),
            ("answer_json", "answer", None),
        ):
            try:
                item[target] = json.loads(item.pop(source)) if item.get(source) else fallback
            except json.JSONDecodeError:
                item[target] = fallback
                item.pop(source, None)
        result.append(item)
    return result


def update_turn_cost(
    session_id: str,
    turn_index: int,
    cost_inr: float,
    db_path: str | Path = DB_PATH,
) -> None:
    """Set the final post-ledger cost on the assistant transcript row."""
    with _database(db_path) as connection:
        connection.execute(
            """UPDATE turns SET cost_inr = ?
               WHERE session_id = ? AND turn_index = ? AND role = 'assistant'""",
            (float(cost_inr), session_id, int(turn_index)),
        )


def _truncate_tokens(text: str, limit: int) -> tuple[str, int]:
    """Truncate with tiktoken when available, with a deterministic fallback."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text)
        if len(tokens) <= limit:
            return text, len(tokens)
        trimmed = encoding.decode(tokens[:limit])
        return trimmed, len(encoding.encode(trimmed))
    except ImportError:
        token_spans = list(re.finditer(r"\w+|[^\w\s]", text, flags=re.UNICODE))
        if len(token_spans) <= limit:
            return text, len(token_spans)
        trimmed = text[:token_spans[limit - 1].end()]
        return trimmed, limit


def maybe_resummarize(
    session: str | dict[str, Any],
    summarizer: Callable[[str], str],
    db_path: str | Path = DB_PATH,
) -> str | None:
    """Regenerate the rolling summary every third user turn, capped at 180 tokens."""
    session_id = session["session_id"] if isinstance(session, dict) else session
    current = load_session(session_id, db_path)
    if current is None:
        raise KeyError(f"Unknown session: {session_id}")
    turn_count = int(current["turn_count"])
    if turn_count == 0 or turn_count % 3 != 0:
        return None
    transcript = "\n".join(
        f'{turn["role"]}: {turn["content"]}'
        for turn in recent_turns(session_id, limit=12, db_path=db_path)
    )
    source = "\n".join(part for part in (current["rolling_summary"], transcript) if part)
    summary = str(summarizer(source)).strip()
    summary, token_count = _truncate_tokens(summary, 180)
    with _database(db_path) as connection:
        connection.execute(
            """UPDATE sessions SET rolling_summary = ?, summary_token_count = ?,
               last_seen = ? WHERE session_id = ?""",
            (summary, token_count, _now(), session_id),
        )
    return summary
