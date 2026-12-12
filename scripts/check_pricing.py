"""Check that model-price metadata is dated and identify non-reportable TBDs."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import load_pricing


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_pricing(path: Path) -> tuple[list[str], list[str]]:
    pricing = load_pricing(path, enforce=False)
    errors: list[str] = []
    blockers: list[str] = []
    if not pricing.get("retrieved_from"):
        errors.append("retrieved_from is required")
    if not DATE_PATTERN.fullmatch(str(pricing.get("retrieved_on", ""))):
        errors.append("retrieved_on must be an ISO date (YYYY-MM-DD)")
    for key in ("usd_to_inr_retrieved_from", "usd_to_inr_retrieved_on"):
        if not pricing.get(key):
            errors.append(f"{key} is required, including when the exchange rate is TBD")
    if str(pricing.get("usd_to_inr_retrieved_from", "")).strip().upper() == "TBD":
        blockers.append("usd_to_inr_retrieved_from=TBD (source not verified)")
    if not DATE_PATTERN.fullmatch(str(pricing.get("usd_to_inr_retrieved_on", ""))):
        errors.append("usd_to_inr_retrieved_on must be an ISO date (YYYY-MM-DD)")

    models = pricing.get("models", {})
    for name, model in models.items():
        if not isinstance(model, dict) or model.get("ref"):
            continue
        if not model.get("retrieved_from"):
            errors.append(f"models.{name}.retrieved_from is required")
        if not DATE_PATTERN.fullmatch(str(model.get("retrieved_on", ""))):
            errors.append(f"models.{name}.retrieved_on must be an ISO date")
        for field in (
            "input_per_1m_tokens_usd",
            "output_per_1m_tokens_usd",
            "cached_input_per_1m_tokens_usd",
        ):
            if field not in model:
                continue
            value = model.get(field, "TBD")
            if not isinstance(value, (int, float)) or value < 0:
                blockers.append(f"models.{name}.{field}={value} (not reportable)")
    for section_name in ("embeddings", "reranker", "vector_db", "infra"):
        section = pricing.get(section_name, {})
        if not isinstance(section, dict):
            errors.append(f"{section_name} must be a mapping")
            continue
        contains_price = any(
            ("usd" in str(key).casefold() or key == "usd_to_inr")
            and not key.endswith(("_retrieved_from", "_retrieved_on"))
            for key in section
        )
        if contains_price:
            if not section.get("retrieved_from"):
                errors.append(f"{section_name}.retrieved_from is required")
            if not DATE_PATTERN.fullmatch(str(section.get("retrieved_on", ""))):
                errors.append(f"{section_name}.retrieved_on must be an ISO date")
            if str(section.get("retrieved_from", "")).strip().upper() == "TBD":
                blockers.append(f"{section_name}.retrieved_from=TBD (source not verified)")
        for key, value in section.items():
            if ("usd" in str(key).casefold() or key == "usd_to_inr") and not key.endswith(
                ("_retrieved_from", "_retrieved_on")
            ):
                if not isinstance(value, (int, float)) or value < 0:
                    blockers.append(f"{section_name}.{key}={value} (not reportable)")
    if not isinstance(pricing.get("usd_to_inr"), (int, float)) or pricing["usd_to_inr"] <= 0:
        blockers.append(f"usd_to_inr={pricing.get('usd_to_inr')} (not reportable)")
    return errors, blockers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pricing", type=Path, default=ROOT / "config" / "pricing.yaml")
    parser.add_argument(
        "--require-complete", action="store_true",
        help="return non-zero while any model rate or FX rate is still TBD",
    )
    args = parser.parse_args(argv)
    errors, blockers = check_pricing(args.pricing)
    if errors:
        print("Pricing metadata errors:")
        for item in errors:
            print(f"- {item}")
        return 2
    print(f"Pricing metadata is dated: {args.pricing}")
    if blockers:
        print("Pricing remains non-reportable until these values are verified:")
        for item in blockers:
            print(f"- {item}")
        return 1 if args.require_complete else 0
    print("All model and FX rates are configured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
