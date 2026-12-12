import pytest

from ParchiAi.pii import (
    InputGuardError,
    RateLimitExceededError,
    clean_controls,
    enforce_rate_limit,
    mask_pii,
    prepare_message,
    reset_rate_limits,
    validate_message_length,
)


def test_pii_masker_covers_requested_indian_identifiers():
    message = (
        "Call +91 98765 43210 or mail anna.user@example.test. "
        "PAN ABCDE1234F; Aadhaar 1234 5678 9012; bank account 1234567890123456; "
        "IFSC HDFC0001234; UPI alice@okaxis; employee ID EMP-12345."
    )
    masked = mask_pii(message)
    assert masked.masked is True
    assert set(masked.pii_types) == {
        "MOBILE", "EMAIL", "PAN", "AADHAAR", "BANK_ACCOUNT",
        "IFSC", "UPI_ID", "EMPLOYEE_ID",
    }
    for raw in (
        "+91 98765 43210", "9876543210", "anna.user@example.test",
        "ABCDE1234F", "1234 5678 9012", "1234567890123456",
        "HDFC0001234", "alice@okaxis", "EMP-12345",
    ):
        assert raw not in masked.text


def test_currency_amount_is_not_mistaken_for_bank_or_phone_number():
    text = "Claim amount ₹50,000 and annual budget INR 1,20,000."
    result = mask_pii(text)
    assert result.masked is False
    assert result.text == text


def test_masking_is_idempotent_and_control_characters_are_removed():
    first = mask_pii("Phone 9876543210; PAN ABCDE1234F")
    second = mask_pii(first.text)
    assert second.text == first.text
    cleaned = clean_controls("hotel\x00 cap\r\nfor\tL3")
    assert all(ord(char) >= 32 for char in cleaned)
    assert "\x00" not in cleaned and "\r" not in cleaned and "\n" not in cleaned


def test_message_length_guard_rejects_oversized_and_prepare_masks():
    with pytest.raises(InputGuardError, match="1000-character"):
        validate_message_length("x" * 1001)
    result = prepare_message("Email alice@example.test")
    assert result.masked
    assert "alice@example.test" not in result.text


def test_per_session_rate_limit_uses_sliding_window_and_session_isolation():
    reset_rate_limits()
    enforce_rate_limit("session-a", now=10.0, limit=2, window_seconds=60)
    enforce_rate_limit("session-a", now=11.0, limit=2, window_seconds=60)
    with pytest.raises(RateLimitExceededError):
        enforce_rate_limit("session-a", now=12.0, limit=2, window_seconds=60)
    enforce_rate_limit("session-b", now=12.0, limit=2, window_seconds=60)
    enforce_rate_limit("session-a", now=71.0, limit=2, window_seconds=60)
    reset_rate_limits()
