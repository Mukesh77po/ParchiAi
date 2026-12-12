"""Generate a deterministic, human-review draft after two-person gold agreement."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EVAL_DIR = ROOT / "data" / "eval"
GOLD_PATH = EVAL_DIR / "gold_tables.yaml"
REGISTRY_PATH = ROOT / "data" / "policies" / "fact_registry.yaml"
OUTPUT_PATH = EVAL_DIR / "questions_v2.jsonl"

SINGLE_FACT_IDS = (
    [f"F-ACC-{number:02}" for number in (1, 2, 3, 4, 5, 7, 8, 9, 10)]
    + [f"F-MEA-{number:02}" for number in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12)]
    + [f"F-TRV-{number:02}" for number in (3, 4, 5, 6)]
    + [f"F-CON-{number:02}" for number in (1, 2, 3)]
)
PAIR_FACTS = [
    ("F-ACC-06", "F-ACC-02"),
    ("F-MEA-02", "F-MEA-03"),
    ("F-APR-01", "F-APR-02"),
    ("F-CON-01", "F-CON-02"),
    ("F-MED-01", "F-MED-02"),
    ("F-LND-01", "F-LND-02"),
    ("F-RMT-01", "F-RMT-03"),
    ("F-REL-01", "F-REL-02"),
    ("F-TRV-05", "F-TRV-06"),
    ("F-ACC-02", "F-ACC-04"),
]
OOP_TEMPLATES = (
    ("G-GAP-PET", "Does reimbursement cover a kennel or pet-transport charge during business travel?",
     "02_travel.md", "2.1"),
    ("G-GAP-UNLISTED-CITY", "May I assign the nearest listed city's hotel tier to an unlisted destination?",
     "03_accommodation.md", "3.2"),
    ("G-GAP-PET", "A pet must accompany me on an approved work flight; is its fare covered?",
     "02_travel.md", "2.1"),
    ("G-GAP-UNLISTED-CITY", "My work destination is missing from the city-tier table; what tier should I use?",
     "03_accommodation.md", "3.2"),
    ("G-GAP-TRAFFIC-FINE", "Can I expense a speeding citation received on a client-site journey?",
     "05_local_conveyance.md", "5.1"),
    ("G-GAP-TRAFFIC-FINE", "A road-violation fine arrived after a business drive; is that expense eligible?",
     "05_local_conveyance.md", "5.1"),
)
FACT_LABELS = {
    "F-ACC-02": "Tier-1 hotel cap for L3",
    "F-ACC-04": "Tier-2 hotel cap for L3",
    "F-ACC-06": "weekend hotel approval and airfare condition",
    "F-MEA-02": "client meal per-attendee limit",
    "F-MEA-03": "alcohol exclusion",
    "F-APR-01": "manager-only approval threshold",
    "F-APR-02": "manager-plus-HR approval threshold",
    "F-CON-01": "per-kilometre bike rate",
    "F-CON-02": "monthly bike reimbursement ceiling",
    "F-MED-01": "OPD annual cap",
    "F-MED-02": "overall medical annual ceiling",
    "F-LND-01": "grade-specific certification cap",
    "F-LND-02": "certification resignation clawback period",
    "F-RMT-01": "monthly internet cap",
    "F-RMT-03": "monthly phone-plan cap",
    "F-REL-01": "grade-specific relocation cap",
    "F-REL-02": "relocation submission deadline",
    "F-TRV-05": "within-city one-way transfer cap",
    "F-TRV-06": "intercity one-way transfer cap",
}
CLARIFICATION_TEMPLATES = (
    ("How much is my business hotel reimbursement?", "Which city?", "03_accommodation.md", "3.2"),
    ("Can I claim this trip?", "What travel mode did you use?", "05_local_conveyance.md", "5.1"),
    ("What is the meal limit for my trip?", "Which city was the trip in?", "04_meals.md", "4.1"),
    ("How much accommodation can I claim?", "Which city is the accommodation in?", "03_accommodation.md", "3.2"),
    ("Can I claim this travel expense?", "What was the travel mode?", "05_local_conveyance.md", "5.1"),
    ("What meal allowance applies?", "Was this a full or partial travel day?", "04_meals.md", "4.1"),
    ("Is this hotel charge within policy?", "Which city and employee grade apply?", "03_accommodation.md", "3.2"),
    ("Can I claim the trip expense?", "Was this ordinary commuting or a business journey?", "05_local_conveyance.md", "5.1"),
)


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _contains_unresolved(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in {"", "TBD", "TODO"}
    if isinstance(value, dict):
        return not value or any(_contains_unresolved(child) for child in value.values())
    if isinstance(value, list):
        return not value or any(_contains_unresolved(child) for child in value)
    return value is None


def load_inputs(gold_path: Path, registry_path: Path):
    gold = _read_yaml(gold_path)
    if gold.get("status") != "agreed":
        raise ValueError(
            "Gold is not reconciled. Two humans must independently fill "
            "gold_tables.A.yaml and gold_tables.B.yaml and run scripts/check_gold.py."
        )
    entries = gold.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Agreed gold table has no entries")
    gold_by_id = {str(entry["id"]): entry for entry in entries}
    unresolved = [
        fact_id for fact_id, entry in gold_by_id.items()
        if _contains_unresolved(entry.get("value"))
    ]
    if unresolved:
        raise ValueError(
            "Unresolved gold values remain; no questions generated: "
            + ", ".join(unresolved)
        )
    registry = _read_yaml(registry_path)
    registry_by_id = {
        str(fact["id"]): fact for fact in registry.get("facts", [])
    }
    missing_registry = sorted(set(SINGLE_FACT_IDS) - set(registry_by_id))
    missing_gold = sorted(set(SINGLE_FACT_IDS) - set(gold_by_id))
    if missing_registry or missing_gold:
        raise ValueError(
            f"Required source facts missing: registry={missing_registry}, gold={missing_gold}"
        )
    return gold_by_id, registry_by_id


def _tier_number(value: Any) -> int:
    match = re.search(r"([123])", str(value))
    if not match:
        raise ValueError(f"City-tier gold value must identify tier 1/2/3, found {value!r}")
    return int(match.group(1))


def _city_for_tier(tier: int, gold: dict[str, dict[str, Any]]) -> str:
    for entry in gold.values():
        city = (entry.get("keys") or {}).get("city")
        if city and str(entry.get("file", "")).endswith("city_tiers.yaml"):
            try:
                if _tier_number(entry["value"]) == tier:
                    return str(city)
            except ValueError:
                continue
    raise ValueError(f"No independently transcribed city for Tier-{tier}")


def _number(value: Any) -> int | float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric gold value")
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        normalized = value.replace(",", "").replace("₹", "").strip()
        try:
            return int(normalized)
        except ValueError:
            return float(normalized)
    raise ValueError(f"expected a numeric gold value, found {value!r}")


def _money(value: Any) -> str:
    return f"₹{_number(value):,.0f}"


def _answer_phrase(fact_id: str, value: Any) -> str:
    if fact_id == "F-ACC-06":
        return "manager approval"
    if fact_id in {"F-TRV-01", "F-TRV-02", "F-MEA-03"}:
        return str(value)
    if fact_id == "F-TRV-03":
        return f"exceeds {_number(value):g} hours"
    if fact_id == "F-TRV-04":
        return f"{_number(value):g} calendar days"
    if fact_id == "F-CON-01":
        return f"{_money(value)} per kilometre"
    if fact_id == "F-CON-03":
        return f"{_number(value):,.0f} kilometres"
    if fact_id == "F-CON-02":
        return _money(value)
    if fact_id.startswith("F-MEA-"):
        return _money(value)
    if fact_id == "F-LND-02":
        return f"{_number(value):g} months"
    if fact_id == "F-REL-02":
        return f"{_number(value):g} calendar days"
    if fact_id.startswith(("F-ACC-", "F-MED-", "F-LND-", "F-RMT-", "F-REL-", "F-APR-")):
        return _money(value)
    if fact_id.startswith("F-GEN-"):
        return f"{_number(value):g} calendar days"
    return str(value)


def _fact_context(fact_id: str, gold: dict[str, dict[str, Any]]) -> tuple[str, str, int | None]:
    keys = gold[fact_id].get("keys") or {}
    grade_key = keys.get("grade")
    grade = (
        str(grade_key[0]) if isinstance(grade_key, list) and grade_key
        else str(grade_key) if isinstance(grade_key, str)
        else "L2"
    )
    tier_key = keys.get("city_tier")
    if tier_key is not None:
        tier = _tier_number(tier_key)
        return grade, _city_for_tier(tier, gold), tier
    default_tier = 1 if fact_id.startswith(("F-TRV-", "F-CON-")) else 2
    return grade, _city_for_tier(default_tier, gold), None


def _question_text(fact_id: str, grade: str, city: str, tier: int | None, index: int) -> str:
    if fact_id.startswith("F-ACC-"):
        if index % 2:
            return f"What is the per-night hotel limit for a {grade} employee travelling to {city}?"
        return f"As {grade} in {city}, what is the maximum reimbursable amount for each hotel night?"
    if fact_id.startswith("F-MEA-"):
        if index % 2:
            return f"What full-day meal per diem applies to a {grade} traveller in {city}?"
        return f"For a business trip to {city}, what daily meal limit applies to grade {grade}?"
    if fact_id == "F-TRV-03":
        return f"For a {grade} flight departing {city}, what scheduled duration makes business class permitted?"
    if fact_id == "F-TRV-04":
        return "How far in advance should I book a known business itinerary?"
    if fact_id in {"F-TRV-05", "F-TRV-06"}:
        journey = "within-city" if fact_id == "F-TRV-05" else "intercity"
        return f"What maximum can I claim for a one-way {journey} airport transfer?"
    if fact_id == "F-CON-01":
        return f"What per-kilometre reimbursement rate applies when I ride my own two-wheeler to a client site in {city}?"
    if fact_id == "F-CON-02":
        return "What is the monthly rupee ceiling for approved business-bike claims?"
    return "How many kilometres of business-bike travel can I claim in a calendar month?"


def _fact_subject(fact_id: str) -> str:
    if fact_id.startswith("F-ACC-"):
        return "hotel nightly cap"
    if fact_id.startswith("F-MEA-"):
        return "full-day meal limit"
    if fact_id == "F-TRV-03":
        return "flight-duration threshold for business class"
    if fact_id == "F-TRV-04":
        return "advance-booking deadline"
    if fact_id in {"F-TRV-05", "F-TRV-06"}:
        return "airport-transfer cap"
    if fact_id == "F-CON-01":
        return "two-wheeler rate"
    if fact_id == "F-CON-02":
        return "monthly reimbursement ceiling"
    return "monthly distance allowance"


def _question(
    qid: str,
    turns: list[str],
    kind: str,
    split: str,
    source_ids: list[str],
    gold: dict[str, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    grade: str = "L2",
    city: str = "Bengaluru",
    answer_contains: list[str] | None = None,
    must_not_say: list[str] | None = None,
    citation: tuple[str, str] | None = None,
    paraphrase_of: str | None = None,
    facts: list[str] | None = None,
) -> dict[str, Any]:
    if citation is None and source_ids:
        fact = registry.get(source_ids[0])
        if fact:
            citation = (str(fact["file"]), str(fact["section"]))
    if citation is None:
        citation = ("01_general_principles.md", "1.1")
    values = {fact_id: gold[fact_id]["value"] for fact_id in source_ids}
    expected = {
        "type": kind,
        "facts": facts if facts is not None else [
            fact_id for fact_id in source_ids if fact_id in registry
        ],
        "gold_values": values,
        "answer_contains": answer_contains or [
            _answer_phrase(fact_id, values[fact_id]) for fact_id in source_ids
        ],
        "citation": {"file": citation[0], "section": citation[1]},
        "must_not_say": must_not_say or [],
        "paraphrase_of": paraphrase_of,
    }
    return {
        "id": qid,
        "turns": turns,
        "profile": {"grade": grade, "home_city": city},
        "expected": expected,
        "split": split,
        "source_fact_ids": source_ids,
    }


def generate_questions(
    gold: dict[str, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(SINGLE_FACT_IDS) != 26:
        raise AssertionError("single-turn fact schedule must contain 26 questions")
    questions: list[dict[str, Any]] = []
    single_source_ids: list[str] = []
    # Three dev source facts and nine test source facts form the 12 pairs.
    # Four additional unpaired single-turn items fill the dev stratum.
    for index, fact_id in enumerate(SINGLE_FACT_IDS):
        grade, city, tier = _fact_context(fact_id, gold)
        split = "dev" if index < 3 or 12 <= index < 16 else "test"
        qid = f"V2-S-{index + 1:02}"
        single_source_ids.append(qid)
        questions.append(_question(
            qid, [_question_text(fact_id, grade, city, tier, index + 1)],
            "single_turn", split, [fact_id], gold, registry,
            grade=grade, city=city,
        ))

    for index, fact_id in enumerate(SINGLE_FACT_IDS[:12]):
        source_id = single_source_ids[index]
        source = next(item for item in questions if item["id"] == source_id)
        split = source["split"]
        grade, city, tier = _fact_context(fact_id, gold)
        phrase = _answer_phrase(fact_id, gold[fact_id]["value"])
        variant_text = (
            f"Could you restate the {_fact_subject(fact_id)} for a {grade} "
            f"employee travelling to {city}?"
        )
        questions.append(_question(
            f"V2-P-{index + 1:02}", [variant_text], "paraphrase", split,
            [fact_id], gold, registry, grade=grade, city=city,
            answer_contains=[phrase], paraphrase_of=source_id,
            facts=[fact_id],
        ))

    multi_fact_ids = (SINGLE_FACT_IDS * 2)[:18]
    for index, fact_id in enumerate(multi_fact_ids):
        grade, city, tier = _fact_context(fact_id, gold)
        split = "dev" if index < 4 else "test"
        phrase = _answer_phrase(fact_id, gold[fact_id]["value"])
        questions.append(_question(
            f"V2-M-{index + 1:02}",
            [
                f"I am {grade} travelling to {city} for business; the expense is a "
                f"{_fact_subject(fact_id)}.",
                f"What exact policy amount or threshold applies to that case?",
            ],
            "multi_turn", split, [fact_id], gold, registry,
            grade=grade, city=city, answer_contains=[phrase],
            facts=[fact_id],
        ))

    for index, (first, followup, filename, section) in enumerate(CLARIFICATION_TEMPLATES):
        split = "dev" if index < 2 else "test"
        questions.append(_question(
            f"V2-C-{index + 1:02}", [f"{first} ({index + 1})"],
            "clarification", split, [], gold, registry,
            citation=(filename, section), answer_contains=[followup],
            facts=[],
        ))

    for index, (gap_id, text, filename, section) in enumerate(OOP_TEMPLATES):
        split = "dev" if index < 2 else "test"
        questions.append(_question(
            f"V2-O-{index + 1:02}", [f"{text} ({index + 1})"],
            "out_of_policy", split, [gap_id], gold, registry,
            citation=(filename, section),
            answer_contains=["Not covered in the current policy (v1.0)"],
            must_not_say=["is reimbursable"], facts=[],
        ))

    for index, (first_id, second_id) in enumerate(PAIR_FACTS):
        first = registry[first_id]
        second = registry[second_id]
        if (first["file"], str(first["section"])) != (second["file"], str(second["section"])):
            raise ValueError(f"Exception sources {first_id}/{second_id} need one shared citation")
        grade, city, _ = _fact_context(first_id, gold)
        if first_id == "F-ACC-06":
            grade, city, _ = _fact_context(second_id, gold)
        split = "dev" if index < 2 else "test"
        sources = [first_id, second_id]
        phrases = []
        for source in sources:
            phrases.append(_answer_phrase(source, gold[source]["value"]))
            if source == "F-ACC-06":
                phrases.append("lowers the total airfare")
        labels = " and ".join(FACT_LABELS[source] for source in sources)
        questions.append(_question(
            f"V2-E-{index + 1:02}",
            [f"For a {grade} employee travelling to {city}, how do the overlapping "
             f"{labels} rules apply together?"],
            "exception", split, sources, gold, registry,
            grade=grade, city=city, answer_contains=phrases,
            citation=(str(first["file"]), str(first["section"])),
            facts=sources,
        ))

    # Output grouping is deterministic and stable; questions are not frozen here.
    return questions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    try:
        gold, registry = load_inputs(args.gold, args.registry)
        questions = generate_questions(gold, registry)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"Question generation stopped: {error}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in questions),
        encoding="utf-8",
    )
    print(
        f"Wrote {len(questions)} draft questions to {args.out}. "
        "Human review is required; this script does not freeze the set."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
