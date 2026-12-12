"""Smoke configured provider adapters through the recorded llm.py interface."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import load_pricing


def _estimate_cost(pricing: dict[str, Any], model: str, usage: dict[str, Any]):
    details = pricing.get("models", {}).get(model, {})
    if not isinstance(details, dict):
        return None
    input_rate = details.get("input_per_1m_tokens_usd")
    output_rate = details.get("output_per_1m_tokens_usd")
    cached_rate = details.get("cached_input_per_1m_tokens_usd", input_rate)
    fx = pricing.get("usd_to_inr")
    cached_tokens = int(usage.get("cached_input_tokens", 0) or 0)
    if not all(
        isinstance(item, (int, float))
        for item in (input_rate, output_rate, cached_rate, fx)
    ):
        return None
    usd = (
        (int(usage.get("input_tokens", 0)) - cached_tokens) * float(input_rate)
        + cached_tokens * float(cached_rate)
        + int(usage.get("output_tokens", 0)) * float(output_rate)
    ) / 1_000_000
    return {"cost_usd": usd, "cost_inr": usd * float(fx)}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("live", "replay"), default="live")
    parser.add_argument(
        "--models", nargs="+",
        default=["small", "large", "baseline_frontier", "judge"],
        help="pricing model aliases to probe; judge is reported separately",
    )
    parser.add_argument("--pricing", type=Path, default=ROOT / "config" / "pricing.yaml")
    args = parser.parse_args(argv)

    os.environ.pop("REPLAY", None)
    os.environ.pop("OFFLINE", None)
    if args.mode == "replay":
        os.environ["REPLAY"] = "1"
    pricing = load_pricing(args.pricing, enforce=False)
    models = pricing.get("models", {})
    from ParchiAi.llm import chat

    failures = 0
    for alias in args.models:
        configured = models.get(alias, {})
        if not isinstance(configured, dict) or not configured.get("model"):
            print(f"{alias}: SKIP — no configured provider/model")
            failures += 1
            continue
        if args.mode == "live" and configured.get("account_confirmed") is not True:
            print(f"{alias}: BLOCKED - confirm this model ID is available on your account")
            failures += 1
            continue
        try:
            response = chat(
                [{"role": "user", "content": "Reply with the single word: ready"}],
                model=alias,
                temperature=0.0,
                max_tokens=8,
            )
        except Exception as error:
            print(f"{alias}: FAIL — {type(error).__name__}: {error}")
            failures += 1
            continue
        report = {
            "model_alias": alias,
            "provider": configured.get("provider"),
            "model": response.model,
            "token_source": response.token_source,
            "usage": {
                key: response.usage.get(key)
                for key in ("input_tokens", "output_tokens", "cached_input_tokens")
            },
            "replayed": response.replayed,
        }
        cost = _estimate_cost(pricing, alias, response.usage)
        if alias == "judge":
            report["judge_cost_separate_from_product_ledger"] = cost or "TBD"
        else:
            report["estimated_product_cost"] = cost or "TBD"
        print(json.dumps(report, ensure_ascii=False))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
