"""Extract structured policy facts from policy chunks into a local SQLite index.

This module consumes only the Markdown-derived chunks passed by ingestion. It
does not depend on evaluation artifacts, registries, or externally curated gold.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from ParchiAi.config import ROOT

DEFAULT_DB_PATH = ROOT / "out" / "policy_facts.sqlite"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _number(raw: str) -> str:
    return raw.replace(",", "").strip()


def _fact(
    output: list[dict[str, Any]],
    *,
    chunk,
    topic: str,
    keys: dict[str, Any],
    value: Any,
    unit: str,
) -> None:
    metadata = chunk.metadata
    output.append({
        "file": str(metadata.get("file") or ""),
        "section": str(metadata.get("section_number") or ""),
        "topic": topic,
        "keys_json": _canonical(keys),
        "value": _canonical(value) if isinstance(value, (dict, list)) else str(value),
        "unit": unit,
        "chunk_id": str(chunk.id),
        "policy_version": str(metadata.get("policy_version") or "v1.0"),
    })


def _grade_keys(label: str) -> list[str]:
    folded = label.casefold().replace(" ", "")
    if folded in {"l1/l2", "l1andl2"}:
        return ["L1", "L2"]
    match = re.fullmatch(r"l([1-4])", folded)
    return [f"L{match.group(1)}"] if match else []


def _parse_tier_tables(chunk, output: list[dict[str, Any]]) -> None:
    text = chunk.text
    file_name = str(chunk.metadata.get("file") or "")
    if file_name == "03_accommodation.md":
        patterns = (
            (
                r"Tier-(?P<tier>[123])\s+cap is\s+(?P<body>[^.]+)",
                "hotel_cap_per_night", "INR",
            ),
        )
        groups = (
            (r"₹\s*([\d,]+)\s+for\s+L1\s+and\s+L2", "L1 and L2"),
            (r"₹\s*([\d,]+)\s+for\s+L3\b", "L3"),
            (r"₹\s*([\d,]+)\s+for\s+L4\b", "L4"),
        )
    elif file_name == "04_meals.md":
        patterns = (
            (
                r"Tier-(?P<tier>[123])\s+rates are\s+(?P<body>[^.]+)",
                "meal_per_diem", "INR",
            ),
        )
        groups = (
            (r"₹\s*([\d,]+)\s+for\s+L1/L2", "L1/L2"),
            (r"₹\s*([\d,]+)\s+for\s+L3\b", "L3"),
            (r"₹\s*([\d,]+)\s+for\s+L4\b", "L4"),
        )
    else:
        return

    for pattern, topic, unit in patterns:
        for tier_match in re.finditer(pattern, text, flags=re.IGNORECASE):
            body = tier_match.group("body")
            for grade_pattern, grade_label in groups:
                match = re.search(grade_pattern, body, flags=re.IGNORECASE)
                if not match:
                    continue
                for grade in _grade_keys(grade_label):
                    _fact(
                        output,
                        chunk=chunk,
                        topic=topic,
                        keys={"city_tier": f"tier_{tier_match.group('tier')}", "grade": grade},
                        value=_number(match.group(1)),
                        unit=unit,
                    )


def _add_match(
    output: list[dict[str, Any]],
    chunk,
    text: str,
    pattern: str,
    topic: str,
    keys: dict[str, Any],
    unit: str,
    *,
    group: int = 1,
    flags: int = re.IGNORECASE,
) -> None:
    match = re.search(pattern, text, flags)
    if match:
        _fact(
            output, chunk=chunk, topic=topic, keys=keys,
            value=_number(match.group(group)), unit=unit,
        )


def _parse_rule_lines(chunk, output: list[dict[str, Any]]) -> None:
    text = chunk.text
    file_name = str(chunk.metadata.get("file") or "")
    section = str(chunk.metadata.get("section_number") or "")
    if file_name in {"00_policy_index.md", "01_general_principles.md"}:
        _add_match(
            output, chunk, text,
            r"(?:within|portal within)\s+(\d+)\s+calendar days",
            "claim_deadline", {"expense_window": "ordinary"}, "calendar_days",
        )
        _add_match(
            output, chunk, text,
            r"(?:deadline|filing period) is\s+(\d+)\s+calendar days after 31 March",
            "claim_deadline", {"expense_window": "fiscal_year_end"}, "calendar_days",
        )
        _add_match(
            output, chunk, text,
            r"respond within\s+(\d+)\s+business days",
            "claim_correction_response_window", {}, "business_days",
        )
        window_match = re.search(
            r"from\s+(\d+)\s+March through\s+(\d+)\s+March.*?"
            r"(?:deadline|filing period) is\s+(\d+)\s+calendar days after 31 March",
            text, re.IGNORECASE,
        )
        if window_match:
            value = {
                "start_month": 3,
                "start_day": int(window_match.group(1)),
                "end_month": 3,
                "end_day": int(window_match.group(2)),
                "deadline_offset_days": int(window_match.group(3)),
            }
            _fact(
                output, chunk=chunk, topic="financial_year_claim_window",
                keys={}, value=value, unit="calendar_days",
            )

    if file_name == "02_travel.md" and section == "2.1":
        if re.search(r"L1 and L2 employees may book economy class", text, re.I):
            for grade in ("L1", "L2"):
                _fact(output, chunk=chunk, topic="flight_class",
                      keys={"grade": grade}, value="economy", unit="class")
        if re.search(r"L3 employees may book premium economy", text, re.I):
            _fact(output, chunk=chunk, topic="flight_class",
                  keys={"grade": "L3"}, value="premium economy", unit="class")
        if re.search(r"otherwise the permitted class is premium economy", text, re.I):
            _fact(output, chunk=chunk, topic="flight_class",
                  keys={"grade": "L4", "duration": "at_or_below_threshold"},
                  value="premium economy", unit="class")
        _add_match(
            output, chunk, text,
            r"exceeds\s+(\d+)\s+hours",
            "business_class_duration_threshold", {"grade": "L4"},
            "scheduled_hours",
        )
        _add_match(
            output, chunk, text,
            r"at least\s+(\d+)\s+calendar days before departure",
            "advance_booking_lead_time", {}, "calendar_days",
        )
        _add_match(
            output, chunk, text,
            r"₹\s*([\d,]+)\s+per one-way journey within a city",
            "airport_transfer_cap",
            {"route": "within_city", "direction": "one_way"},
            "INR",
        )
        _add_match(
            output, chunk, text,
            r"₹\s*([\d,]+)\s+per one-way intercity transfer",
            "airport_transfer_cap",
            {"route": "intercity", "direction": "one_way"},
            "INR",
        )

    if file_name == "04_meals.md" and section == "4.1":
        _add_match(
            output, chunk, text,
            r"at most\s+(\d+)%\s+of the relevant daily cap",
            "partial_day_per_diem_fraction", {}, "percent",
        )
        _add_match(
            output, chunk, text,
            r"Tips above\s+(\d+)%\s+of the pre-tax bill",
            "maximum_tip_percent_of_pretax_bill", {}, "percent",
        )
        _add_match(
            output, chunk, text,
            r"up to\s+₹\s*([\d,]+)\s+per external attendee",
            "client_meal_limit_per_attendee", {}, "INR",
        )
        _add_match(
            output, chunk, text,
            r"total event cap (?:is|of)\s+₹\s*([\d,]+)",
            "client_meal_event_cap", {}, "INR",
        )

    if file_name == "05_local_conveyance.md" and section == "5.1":
        _add_match(
            output, chunk, text,
            r"reimburse\s+₹\s*([\d,]+)\s+per kilometre",
            "personal_two_wheeler_rate", {"purpose": "client_site"}, "INR_per_km",
        )
        _add_match(
            output, chunk, text,
            r"limited to\s+([\d,]+)\s+kilometres",
            "monthly_bike_distance_cap", {}, "km",
        )
        _add_match(
            output, chunk, text,
            r"and\s+₹\s*([\d,]+)\s+per employee per calendar month",
            "monthly_bike_reimbursement_cap", {}, "INR",
        )
        _add_match(
            output, chunk, text,
            r"journey exceeding\s+([\d,]+)\s+kilometres by road",
            "road_journey_manager_approval_distance", {"comparator": "greater_than"}, "km",
        )

    if file_name == "06_medical.md" and section == "6.1":
        for pattern, topic in (
            (r"combined OPD cap is\s+₹\s*([\d,]+)", "combined_opd_annual_cap"),
            (r"Dental treatment is covered up to\s+₹\s*([\d,]+)", "dental_annual_cap"),
            (r"vision examination and prescription lenses are covered up to\s+₹\s*([\d,]+)", "corrective_vision_annual_cap"),
            (r"overall medical ceiling of\s+₹\s*([\d,]+)", "overall_medical_annual_cap"),
        ):
            _add_match(
                output, chunk, text, pattern, topic,
                {"period": "financial_year"}, "INR_per_employee_per_financial_year",
            )

    if file_name == "07_learning_and_development.md" and section == "7.1":
        cap_match = re.search(
            r"annual reimbursement cap is\s+₹\s*([\d,]+)\s+for L1/L2,\s*"
            r"₹\s*([\d,]+)\s+for L3,\s+and\s+₹\s*([\d,]+)\s+for L4",
            text, re.IGNORECASE,
        )
        if cap_match:
            for grade, amount in zip(("L1", "L2", "L3", "L4"),
                                     (cap_match.group(1), cap_match.group(2), cap_match.group(3),
                                      cap_match.group(3))):
                _fact(output, chunk=chunk, topic="certification_annual_cap",
                      keys={"grade": grade}, value=_number(amount), unit="INR")
        _add_match(
            output, chunk, text,
            r"within\s+(\d+)\s+days after completion",
            "submit_after_completion", {}, "days",
        )
        _add_match(
            output, chunk, text,
            r"resigns within\s+(\d+)\s+months",
            "resignation_clawback_period", {}, "months",
        )
        if re.search(r"one-twelfth for each remaining full month", text, re.I):
            _fact(output, chunk=chunk, topic="clawback_per_remaining_full_month",
                  keys={"denominator": "months"}, value="1/12", unit="fraction_per_month")

    if file_name == "08_remote_work_allowance.md" and section == "8.1":
        for pattern, topic, keys, unit in (
            (r"home-internet allowance up to\s+₹\s*([\d,]+)", "monthly_internet_cap", {}, "INR"),
            (r"mobile-phone plan may be claimed up to\s+₹\s*([\d,]+)", "monthly_phone_plan_cap", {}, "INR"),
            (r"furniture allowance of up to\s+₹\s*([\d,]+)", "one_time_furniture_cap", {}, "INR"),
            (r"one desk or desk chair", "ergonomic_furniture_item_count",
             {"eligible_items": ["desk", "desk chair"]}, "items"),
        ):
            if topic == "ergonomic_furniture_item_count":
                if re.search(pattern, text, re.I):
                    _fact(output, chunk=chunk, topic=topic, keys=keys, value="1", unit=unit)
            else:
                _add_match(output, chunk, text, pattern, topic, keys, unit)
        if re.search(r"one-time ergonomic furniture allowance", text, re.I):
            _fact(output, chunk=chunk, topic="ergonomic_allowance_uses_per_employee",
                  keys={}, value="1", unit="occurrences_during_employment")

    if file_name == "09_relocation.md" and section == "9.1":
        cap_match = re.search(
            r"cap:\s*₹\s*([\d,]+)\s+for L1/L2,\s*₹\s*([\d,]+)\s+for L3,\s+"
            r"and\s+₹\s*([\d,]+)\s+for L4",
            text, re.IGNORECASE,
        )
        if cap_match:
            for grade, amount in (
                ("L1", cap_match.group(1)), ("L2", cap_match.group(1)),
                ("L3", cap_match.group(2)), ("L4", cap_match.group(3)),
            ):
                _fact(output, chunk=chunk, topic="relocation_cap",
                      keys={"grade": grade}, value=_number(amount), unit="INR")
        _add_match(
            output, chunk, text,
            r"up to\s+(\d+)\s+nights of temporary accommodation",
            "temporary_accommodation_limit", {}, "nights",
        )
        _add_match(
            output, chunk, text,
            r"within\s+(\d+)\s+calendar days after the employee's start date",
            "relocation_submission_deadline", {}, "calendar_days",
        )
        _add_match(
            output, chunk, text,
            r"single service above\s+₹\s*([\d,]+)",
            "single_service_preapproval_threshold", {}, "INR",
        )
        if re.search(r"one-time lump-sum cap", text, re.I):
            _fact(output, chunk=chunk, topic="relocation_cap_occurrences",
                  keys={}, value="1", unit="times_per_eligible_employee")

    if file_name == "10_approval_matrix.md" and section == "10.1":
        for pattern, topic, keys in (
            (r"at or below\s+₹\s*([\d,]+)", "manager_only_approval", {"comparator": "at_or_below"}),
            (r"from\s+₹\s*([\d,]+)\s+through\s+₹\s*[\d,]+", "manager_and_hr_approval_lower", {"range_start": "inclusive"}),
            (r"above\s+₹\s*([\d,]+)", "department_head_approval_threshold", {"comparator": "above"}),
        ):
            _add_match(output, chunk, text, pattern, topic, keys, "INR")
        _add_match(output, chunk, text, r"decide or request more information within\s+(\d+)\s+business days",
                   "approver_decision_service_level", {}, "business_days")
        _add_match(output, chunk, text, r"compliance check within\s+(\d+)\s+business days",
                   "finance_compliance_service_level", {}, "business_days")

    if file_name == "11_exceptions.md" and section == "11.1":
        _add_match(
            output, chunk, text,
            r"at most\s+(\d+)\s+approved exception requests per financial quarter",
            "exception_request_cap", {}, "requests_per_quarter",
        )


def _parse_markdown_tables(chunk, output: list[dict[str, Any]]) -> None:
    """Extract rows from Markdown tables; row groups remain in one source chunk."""
    lines = chunk.text.splitlines()
    index = 0
    while index + 1 < len(lines):
        if not lines[index].lstrip().startswith("|") or not lines[index + 1].lstrip().startswith("|"):
            index += 1
            continue
        headers = [cell.strip().casefold() for cell in lines[index].strip().strip("|").split("|")]
        separators = [cell.strip().replace(":", "").replace("-", "") for cell in
                      lines[index + 1].strip().strip("|").split("|")]
        if not headers or not all(not cell for cell in separators):
            index += 1
            continue
        value_col = next((i for i, name in enumerate(headers)
                          if re.search(r"(value|cap|rate|amount|limit|maximum|per diem)", name)), None)
        if value_col is None:
            index += 2
            continue
        index += 2
        while index < len(lines) and lines[index].lstrip().startswith("|"):
            cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            if len(cells) == len(headers):
                value = cells[value_col]
                if value:
                    keys = {
                        re.sub(r"\W+", "_", header).strip("_"): cell
                        for col, (header, cell) in enumerate(zip(headers, cells))
                        if col != value_col and cell
                    }
                    unit = "INR" if "₹" in value else "table_value"
                    cleaned = re.sub(r"₹|[,]", "", value).strip()
                    topic = re.sub(r"\W+", "_", headers[value_col]).strip("_")
                    _fact(output, chunk=chunk, topic=topic, keys=keys,
                          value=cleaned, unit=unit)
            index += 1


def parse_policy_chunks(chunks: Iterable[Any]) -> list[dict[str, Any]]:
    """Parse Markdown tables and known policy-rule prose from ingestion chunks."""
    output: list[dict[str, Any]] = []
    for chunk in chunks:
        _parse_markdown_tables(chunk, output)
        _parse_tier_tables(chunk, output)
        _parse_rule_lines(chunk, output)
    unique: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for fact in output:
        key = (
            fact["policy_version"], fact["file"], fact["section"],
            fact["topic"], fact["keys_json"],
        )
        unique.setdefault(key, fact)
    return list(unique.values())


def _database_path(path: str | Path | None = None) -> Path:
    return Path(path or os.getenv("PARCHIAI_POLICY_FACTS_DB", DEFAULT_DB_PATH))


def _ensure_policy_facts_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS policy_facts (
            file TEXT NOT NULL,
            section TEXT NOT NULL,
            topic TEXT NOT NULL,
            keys_json TEXT NOT NULL,
            value TEXT NOT NULL,
            unit TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            policy_version TEXT NOT NULL,
            UNIQUE(policy_version, file, section, topic, keys_json)
        )
    """)


def policy_facts_version_exists(
    db_path: str | Path | None, policy_version: str
) -> bool:
    path = _database_path(db_path)
    if not path.exists():
        return False
    try:
        with sqlite3.connect(path) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='policy_facts'"
            ).fetchone()
            if table is None:
                return False
            return connection.execute(
                "SELECT 1 FROM policy_facts WHERE policy_version=? LIMIT 1",
                (policy_version,),
            ).fetchone() is not None
    except sqlite3.Error:
        return False


def build_policy_facts(
    chunks: Iterable[Any],
    *,
    db_path: str | Path | None = None,
    policy_version: str | None = None,
) -> int:
    """Replace structured facts for one policy version; return stored row count."""
    facts = parse_policy_chunks(chunks)
    version = policy_version or (
        facts[0]["policy_version"] if facts else "v1.0"
    )
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        _ensure_policy_facts_schema(connection)
        connection.execute("DELETE FROM policy_facts WHERE policy_version=?", (version,))
        connection.executemany(
            """INSERT OR REPLACE INTO policy_facts
               (file, section, topic, keys_json, value, unit, chunk_id, policy_version)
               VALUES (:file, :section, :topic, :keys_json, :value, :unit, :chunk_id, :policy_version)""",
            [fact for fact in facts if fact["policy_version"] == version],
        )
        count = connection.execute(
            "SELECT COUNT(*) FROM policy_facts WHERE policy_version=?", (version,)
        ).fetchone()[0]
    return int(count)


def refresh_policy_facts(
    changed_chunks: Iterable[Any],
    *,
    affected_chunk_ids: Iterable[str],
    affected_sections: Iterable[tuple[str, str]] = (),
    policy_version: str,
    db_path: str | Path | None = None,
) -> int:
    """Replace facts only for sections containing changed/removed chunks."""
    facts = [
        fact for fact in parse_policy_chunks(changed_chunks)
        if fact["policy_version"] == policy_version
    ]
    affected_ids = sorted({str(value) for value in affected_chunk_ids if value})
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        _ensure_policy_facts_schema(connection)
        if affected_ids:
            placeholders = ",".join("?" for _ in affected_ids)
            connection.execute(
                f"DELETE FROM policy_facts WHERE policy_version=? "
                f"AND chunk_id IN ({placeholders})",
                [policy_version, *affected_ids],
            )
        sections = sorted({
            (str(file_name), str(section))
            for file_name, section in affected_sections
        })
        for file_name, section in sections:
            connection.execute(
                "DELETE FROM policy_facts WHERE policy_version=? AND file=? AND section=?",
                (policy_version, file_name, section),
            )
        if facts:
            connection.executemany(
                """INSERT OR REPLACE INTO policy_facts
                   (file, section, topic, keys_json, value, unit, chunk_id, policy_version)
                   VALUES (:file, :section, :topic, :keys_json, :value, :unit, :chunk_id, :policy_version)""",
                facts,
            )
        count = connection.execute(
            "SELECT COUNT(*) FROM policy_facts WHERE policy_version=?",
            (policy_version,),
        ).fetchone()[0]
    return int(count)


def lookup_policy_fact(
    topic: str,
    keys: dict[str, Any],
    policy_version: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    path = _database_path(db_path)
    if not path.exists():
        return None
    try:
        with sqlite3.connect(path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """SELECT file, section, topic, keys_json, value, unit, chunk_id, policy_version
                   FROM policy_facts
                   WHERE policy_version=? AND topic=? AND keys_json=?""",
                (policy_version, topic, _canonical(keys)),
            ).fetchone()
    except sqlite3.Error:
        return None
    return dict(row) if row else None
