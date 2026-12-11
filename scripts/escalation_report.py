"""Summarize logged rule-based routing signals and small/large model mix."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS = ROOT / "out" / "routing_events.jsonl"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--profile")
    args = parser.parse_args(argv)
    if not args.events.exists():
        print(f"No routing event log found at {args.events}")
        return 0

    events = []
    for line_number, line in enumerate(args.events.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            print(f"Invalid routing event at {args.events}:{line_number}: {error}", file=sys.stderr)
            return 1
        if args.profile and event.get("profile") != args.profile:
            continue
        events.append(event)

    signal_counts = Counter(
        signal for event in events for signal in event.get("signals", [])
    )
    model_counts = Counter(
        "small" if event.get("model_ref") == "small"
        else "large" if event.get("model_ref") == "large"
        else str(event.get("model_ref") or "unknown")
        for event in events
    )
    escalated = sum(bool(event.get("escalated")) for event in events)
    print(f"Routing decisions: {len(events)}")
    print(f"Escalated decisions: {escalated}")
    print("Model mix:")
    for model, count in sorted(model_counts.items()):
        print(f"  {model}: {count}")
    print("Signal counts:")
    for signal, count in sorted(signal_counts.items()):
        print(f"  {signal}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
