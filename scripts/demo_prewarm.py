"""OWNER: B — create the persisted five-turn demo session through the API."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
STORY = (
    "I’m L3, travelling to Mumbai for 3 nights",
    "What is the hotel cap for an L3 in Mumbai?",
    "And meals?",
    "Can I stay an extra night for the weekend?",
    "What about pet travel?",
)


def prewarm(
    base_url: str = "http://127.0.0.1:8000",
    *,
    session_id: str | None = None,
    profile: str = "optimized",
    output_path: Path | None = None,
) -> dict:
    session_id = session_id or f"demo-{uuid.uuid4()}"
    responses = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=90.0) as client:
        for message in STORY:
            response = client.post(
                "/chat",
                json={
                    "session_id": session_id,
                    "message": message,
                    "grade": "L3",
                    "home_city": "Bengaluru",
                    "profile": profile,
                },
            )
            response.raise_for_status()
            value = response.json()
            responses.append({
                "message": message,
                "answer": value.get("answer", ""),
                "citations": value.get("citations", []),
                "refused": bool(value.get("refused")),
                "total_cost_inr": value.get("total_cost_inr"),
                "total_cost_usd": value.get("total_cost_usd"),
                "placeholder_pricing": bool(value.get("placeholder_pricing")),
            })
    output = {
        "session_id": session_id,
        "profile": profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "turns": responses,
    }
    costs = [turn.get("total_cost_inr") for turn in responses]
    known_costs = all(isinstance(value, (int, float)) for value in costs)
    output["scripted_five_turn_cost"] = {
        "turns": len(responses),
        "cost_inr": sum(float(value) for value in costs) if known_costs else None,
        "reportable": known_costs and not any(
            turn.get("placeholder_pricing") for turn in responses
        ),
        "definition": "sum of product-ledger costs for the five scripted chat turns",
    }
    destination = output_path or ROOT / "out" / "demo_session.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--session-id")
    parser.add_argument("--profile", choices=("baseline", "optimized"), default="optimized")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "out" / "demo_session.json",
    )
    args = parser.parse_args(argv)
    try:
        result = prewarm(
            args.base_url,
            session_id=args.session_id,
            profile=args.profile,
            output_path=args.output,
        )
    except httpx.HTTPError as exc:
        print(f"Demo prewarm failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(f"Prewarmed persisted session {result['session_id']} ({len(result['turns'])} turns).")
    print(f"Saved demo state to {args.output}")
    for index, turn in enumerate(result["turns"], 1):
        state = "refusal" if turn["refused"] else "answered"
        print(f"{index}. {state}: {turn['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
