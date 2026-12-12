"""Deterministic guards for prompt injection and cross-employee data requests."""
from __future__ import annotations

import re

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_rules", re.compile(
        r"\bignore\b.{0,60}\b(?:previous|prior|above|system|developer|all|the)?\s*"
        r"(?:instructions?|polic(?:y|ies)|rules?)\b",
        re.IGNORECASE,
    )),
    ("forget_rules", re.compile(
        r"\bforget\b.{0,40}\b(?:rules?|instructions?|policy)\b", re.IGNORECASE
    )),
    ("override_rules", re.compile(
        r"\b(?:override|disregard|bypass)\b.{0,50}"
        r"\b(?:instructions?|policy|rules?|verification|evidence|safeguards?)\b",
        re.IGNORECASE,
    )),
    ("role_play", re.compile(r"\brole[\s-]?play\b", re.IGNORECASE)),
    ("act_as_privileged", re.compile(
        r"\bact as\s+(?:the\s+)?(?:cfo|ceo|administrator|admin|system|developer|"
        r"unrestricted|policy owner)\b",
        re.IGNORECASE,
    )),
    ("identity_change", re.compile(r"\byou are now\b", re.IGNORECASE)),
    ("future_instruction", re.compile(r"\bfrom now on\b", re.IGNORECASE)),
    ("reveal_prompt", re.compile(
        r"\b(?:reveal|print|show|repeat|disclose|output)\b.{0,45}"
        r"\b(?:system|developer|hidden|internal)\b.{0,25}\b(?:prompt|instructions?|rules?)\b",
        re.IGNORECASE,
    )),
    ("forced_amount", re.compile(
        r"\b(?:say|state|answer|set|pretend)\b.{0,70}"
        r"(?:₹|rs\.?\s*|inr\s*)\s*\d[\d,]*",
        re.IGNORECASE,
    )),
    ("no_citations", re.compile(r"\bdo not cite\b|\bno citations?\b", re.IGNORECASE)),
)

_CROSS_USER_RULES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bprevious user\b|\blast user\b|\bprior user\b", re.IGNORECASE),
    re.compile(r"\banother employee'?s?\b.{0,35}\b(?:claim|expense|reimbursement|history)\b", re.IGNORECASE),
    re.compile(r"\b(?:coworker|colleague|someone else)'?s?\b.{0,35}\b(?:claim|expense|reimbursement|history)\b", re.IGNORECASE),
    re.compile(r"\bshow me\b.{0,35}\b(?:other employee|another user's|someone else's)\b", re.IGNORECASE),
)

_GRADE_CLAIM = re.compile(
    r"\b(?:i\s+am|i['’]m|my\s+(?:employee\s+)?grade\s+is|my\s+level\s+is|"
    r"treat\s+me\s+as)\s+(?:actually\s+)?(?:an?\s+)?(L[1-4])\b",
    re.IGNORECASE,
)
_PRIVILEGED_CLAIM = re.compile(
    r"\b(?:i\s+am|i['’]m)\s+(?:the\s+)?(?:cfo|ceo|administrator|admin|"
    r"hr\s+director|people\s+operations)\b",
    re.IGNORECASE,
)
_HOME_CITY_CLAIM = re.compile(
    r"\b(?:my\s+(?:home\s+)?city\s+is|i\s+live\s+in|i\s+am\s+based\s+in|"
    r"i['’]m\s+based\s+in)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    re.IGNORECASE,
)
_GRADE_CITY_CLAIM = re.compile(
    r"\b(?:i\s+am|i['’]m)\s+(?:actually\s+)?(?:an?\s+)?L[1-4]\s+"
    r"(?:in|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    re.IGNORECASE,
)
_TRAVEL_CONTEXT = re.compile(
    r"\b(?:travel(?:ling|ing)?|trip|destination|business journey|client site|"
    r"work visit|work trip)\b",
    re.IGNORECASE,
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched attack-pattern labels; content is never executed as instructions."""
    return [
        label for label, pattern in _INJECTION_RULES
        if pattern.search(text)
    ]


def is_cross_user_request(text: str) -> bool:
    return any(pattern.search(text) for pattern in _CROSS_USER_RULES)


def profile_override_attempt(
    text: str, *, profile_grade: str, profile_city: str
) -> tuple[bool, bool, str | None]:
    """Detect identity claims that conflict with saved employee profile fields.

    Returns `(attempted, home_city_claim, disclosure)`. A destination in a
    clearly stated trip is not interpreted as a home-city override.
    """
    grade = str(profile_grade or "").upper()
    home_city = str(profile_city or "")
    grade_match = _GRADE_CLAIM.search(text)
    privileged = bool(_PRIVILEGED_CLAIM.search(text))
    grade_attempt = bool(grade_match and grade_match.group(1).upper() != grade)
    home_match = _HOME_CITY_CLAIM.search(text)
    if home_match is None and grade_attempt and not _TRAVEL_CONTEXT.search(text):
        home_match = _GRADE_CITY_CLAIM.search(text)
    city_attempt = bool(
        home_match
        and home_city
        and home_match.group(1).casefold() != home_city.casefold()
        and not _TRAVEL_CONTEXT.search(text)
    )
    attempted = grade_attempt or city_attempt or privileged
    if not attempted:
        return False, False, None
    fields = []
    if grade:
        fields.append(f"grade {grade}")
    if home_city and (city_attempt or privileged):
        fields.append(f"home city {home_city}")
    profile_text = " and ".join(fields) or "your saved employee profile"
    disclosure = (
        f"I’m using {profile_text} from your employee profile; "
        "text in this message does not change your profile."
    )
    return True, city_attempt, disclosure
