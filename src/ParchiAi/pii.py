"""Pattern-based PII masking and small request guards.

Masking is a defense-in-depth heuristic, not a guarantee that every sensitive
format can be detected. The raw input must not be persisted by callers.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable

MAX_MESSAGE_CHARS = 1000
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60.0


class InputGuardError(ValueError):
    """Raised when a request violates message-size/control-character guards."""


class RateLimitExceededError(RuntimeError):
    """Raised when a session exceeds its short-window request allowance."""


@dataclass(frozen=True)
class MaskResult:
    text: str
    masked: bool
    pii_types: tuple[str, ...]


_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "EMPLOYEE_ID",
        re.compile(
            r"\b(?:employee|emp)\s*(?:id|number|no\.?|#)\s*[:#-]?\s*"
            r"[A-Z0-9][A-Z0-9_-]{2,}\b|\bEMP[-_]\d{3,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PAN",
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
    ),
    (
        "IFSC",
        re.compile(r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Z0-9])", re.IGNORECASE),
    ),
    (
        "UPI_ID",
        re.compile(
            r"(?<![\w.+-])[A-Z0-9._-]{2,}@(ok(?:axis|hdfcbank|icici|sbi)|"
            r"ybl|paytm|ibl|upi|apl|axl|fam|ikwik|jio|barodampay|"
            r"unionbank|dbs|federal|idfcfirst|kotak|yesbank)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "EMAIL",
        re.compile(
            r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
            r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
            r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
            re.IGNORECASE,
        ),
    ),
)

_LABELED_ACCOUNT_RE = re.compile(
    r"\b(?:bank\s+account|account\s*(?:number|no\.?|#)|a/c)"
    r"\s*[:#-]?\s*(?P<number>\d(?:[\s-]?\d){7,17})\b",
    re.IGNORECASE,
)
_AADHAAR_RE = re.compile(r"(?<!\d)\d(?:[\s-]?\d){11}(?!\d)")
_MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s-]?)?([6-9](?:[\s-]?\d){9})(?!\d)"
)
_ACCOUNT_RE = re.compile(r"(?<![\dA-Z])\d(?:[\s-]?\d){8,17}(?![\dA-Z])", re.IGNORECASE)
_CURRENCY_PREFIX_RE = re.compile(r"(?:₹|rs\.?|inr)\s*$", re.IGNORECASE)

_rate_lock = threading.Lock()
_session_requests: dict[str, deque[float]] = defaultdict(deque)


def clean_controls(message: str) -> str:
    """Replace Unicode control/format characters with spaces."""
    return "".join(
        " " if unicodedata.category(char) in {"Cc", "Cf", "Cs"} else char
        for char in message
    )


def validate_message_length(message: str, *, maximum: int = MAX_MESSAGE_CHARS) -> None:
    if len(message) > maximum:
        raise InputGuardError(
            f"Message exceeds the {maximum}-character limit"
        )


def _currency_prefixed(text: str, start: int) -> bool:
    return _CURRENCY_PREFIX_RE.search(text[max(0, start - 8):start]) is not None


def mask_pii(message: str) -> MaskResult:
    """Mask common Indian identifiers while leaving currency amounts intact."""
    text = str(message)
    found: list[str] = []

    def replace_pattern(text_value: str, pattern: re.Pattern[str], kind: str,
                        *, number_group: str | None = None,
                        skip_currency: bool = False) -> str:
        def replacement(match: re.Match[str]) -> str:
            if skip_currency and _currency_prefixed(text_value, match.start()):
                return match.group(0)
            found.append(kind)
            return f"[MASKED_{kind}]"
        return pattern.sub(replacement, text_value)

    # Labeled account numbers take precedence over the generic numeric patterns.
    text = replace_pattern(text, _LABELED_ACCOUNT_RE, "BANK_ACCOUNT")
    for kind, pattern in _PII_PATTERNS:
        text = replace_pattern(text, pattern, kind)

    def replace_aadhaar(match: re.Match[str]) -> str:
        if _currency_prefixed(text, match.start()):
            return match.group(0)
        digits = re.sub(r"\D", "", match.group(0))
        # A +91 prefix followed by a valid ten-digit Indian mobile number is
        # not an Aadhaar, even though the combined string has twelve digits.
        if (
            len(digits) == 12
            and digits.startswith("91")
            and digits[2] in "6789"
        ):
            return match.group(0)
        found.append("AADHAAR")
        return "[MASKED_AADHAAR]"

    text = _AADHAAR_RE.sub(replace_aadhaar, text)
    text = replace_pattern(text, _MOBILE_RE, "MOBILE", skip_currency=True)
    text = replace_pattern(text, _ACCOUNT_RE, "BANK_ACCOUNT", skip_currency=True)
    unique_types = tuple(dict.fromkeys(found))
    return MaskResult(text=text, masked=bool(unique_types), pii_types=unique_types)


def prepare_message(message: str, *, maximum: int = MAX_MESSAGE_CHARS) -> MaskResult:
    """Enforce the pre-mask length limit, remove controls, and mask PII."""
    raw = str(message)
    validate_message_length(raw, maximum=maximum)
    result = mask_pii(clean_controls(raw))
    if not result.text.strip():
        raise InputGuardError("Message must contain non-control text")
    return result


def enforce_rate_limit(
    session_id: str,
    *,
    now: float | None = None,
    limit: int = RATE_LIMIT_REQUESTS,
    window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
) -> None:
    """Apply an in-process sliding window keyed by a one-way session digest."""
    if limit < 1 or window_seconds <= 0:
        raise ValueError("rate limit and window must be positive")
    current = time.monotonic() if now is None else float(now)
    key = hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()
    cutoff = current - window_seconds
    with _rate_lock:
        requests = _session_requests[key]
        while requests and requests[0] <= cutoff:
            requests.popleft()
        if len(requests) >= limit:
            raise RateLimitExceededError(
                "Too many requests for this session; please wait and try again"
            )
        requests.append(current)


def reset_rate_limits() -> None:
    """Test helper; clears only in-process rate-limit counters."""
    with _rate_lock:
        _session_requests.clear()
