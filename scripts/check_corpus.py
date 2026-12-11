"""Lint the policy corpus, registry references, and key cross-file invariants."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies" / "v1.0"
REGISTRY_PATH = ROOT / "data" / "policies" / "fact_registry.yaml"
FAILURES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)


def main() -> int:
    policy_files = sorted(POLICY_DIR.glob("*.md"))
    if not policy_files:
        fail(f"No Markdown policy files found in {POLICY_DIR}")

    sections: dict[tuple[str, str], str] = {}
    for path in policy_files:
        text = path.read_text(encoding="utf-8")
        if not re.search(r"(?im)^Effective date:\s*\d{4}-\d{2}-\d{2}\s*$", text):
            fail(f"{path.name}: missing ISO effective date")
        if not re.search(r"(?im)^Policy owner:\s*\S.+$", text):
            fail(f"{path.name}: missing policy owner")
        headings = list(re.finditer(r"(?m)^##\s+(\d+(?:\.\d+)*)\s+(.+?)\s*$", text))
        if not headings:
            fail(f"{path.name}: no numbered section headings")
            continue
        for index, heading in enumerate(headings):
            start = heading.end()
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            body = text[start:end].strip()
            words = re.findall(r"\b[\w₹]+(?:[’'-][\w]+)*\b", body, flags=re.UNICODE)
            if len(words) < 150 or len(words) > 400:
                fail(
                    f"{path.name} §{heading.group(1)}: {len(words)} words "
                    "(required range 150–400)"
                )
            sections[(path.name, heading.group(1))] = body

    try:
        registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        fail(f"Cannot read fact registry: {exc}")
        registry = {}
    if registry.get("effective_date") != "2026-12-01" or not registry.get("policy_owner"):
        fail("Fact registry must include the policy effective date and owner")

    facts = registry.get("facts", [])
    ids: set[str] = set()
    for fact in facts:
        fact_id = fact.get("id", "")
        if not fact_id or fact_id in ids:
            fail(f"Missing or duplicate registry fact id: {fact_id!r}")
        ids.add(fact_id)
        key = (fact.get("file", ""), str(fact.get("section", "")))
        if key not in sections:
            fail(f"{fact_id}: does not resolve to a real heading: {key[0]} §{key[1]}")

    # These checks intentionally compare the policy's core numerical rules across
    # files, preventing a valid-looking but contradictory release from passing.
    accommodations = sections.get(("03_accommodation.md", "3.2"), "")
    required_hotel_values = (
        "₹4,500 for L1 and L2", "₹7,000 for L3", "₹10,000 for L4",
        "₹3,000 for L1 and L2", "₹4,500 for L3", "₹6,500 for L4",
        "₹2,000 for L1 and L2", "₹3,000 for L3", "₹4,000 for L4",
    )
    for value in required_hotel_values:
        if value not in accommodations:
            fail(f"Accommodation tier caps missing or inconsistent: {value}")
    principles = sections.get(("01_general_principles.md", "1.1"), "")
    index = sections.get(("00_policy_index.md", "0.1"), "")
    if "30 calendar days" not in principles or "60 calendar days" not in principles:
        fail("General claim deadlines do not match the required 30/60-day windows")
    if "30 calendar days" not in index or "60 calendar days" not in index:
        fail("Policy index filing windows disagree with general principles")
    approvals = sections.get(("10_approval_matrix.md", "10.1"), "")
    for value in ("at or below ₹5,000", "₹5,001 through ₹25,000", "above ₹25,000"):
        if value not in approvals:
            fail(f"Approval boundary missing or inconsistent: {value}")
    learning = sections.get(("07_learning_and_development.md", "7.1"), "")
    if "12 months" not in learning or "prorated basis" not in learning:
        fail("Certification clawback must be prorated for 12 months")
    try:
        city_tiers = yaml.safe_load(
            (POLICY_DIR / "city_tiers.yaml").read_text(encoding="utf-8")
        ) or {}
    except (OSError, yaml.YAMLError) as exc:
        fail(f"Cannot read city tiers: {exc}")
        city_tiers = {}
    if city_tiers.get("effective_date") != "2026-12-01" or not city_tiers.get("policy_owner"):
        fail("City tier file must include the policy effective date and owner")
    expected_tier1 = {"Mumbai", "Delhi", "Bengaluru"}
    if set(city_tiers.get("tiers", {}).get("tier_1", [])) != expected_tier1:
        fail("Tier-1 city list disagrees with accommodation policy")
    if not all(city in accommodations for city in expected_tier1):
        fail("Accommodation policy must identify every Tier-1 city")

    if FAILURES:
        print(f"Corpus check failed: {len(FAILURES)} issue(s)")
        for message in FAILURES:
            print(f"- {message}")
        return 1
    print(
        f"Corpus check passed: {len(policy_files)} policy files, "
        f"{len(sections)} numbered sections, {len(facts)} registry facts."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
