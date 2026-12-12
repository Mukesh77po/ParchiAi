"""Recompute ledger row charges, turn summaries, stage coverage, and token sources."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import load_pricing
from ParchiAi.ledger import LEDGER_COLUMNS, SUMMARY_STAGE
from ParchiAi.types import STAGES, fmt_money

USD_TOLERANCE = 0.000001
INR_TOLERANCE = 0.0001


def _resolve_model(pricing, model):
    models = pricing.get("models", {})
    key = str(model or "")
    visited = set()
    while key in models and isinstance(models[key], dict) and "ref" in models[key]:
        if key in visited:
            raise ValueError(f"cyclic model reference {key}")
        visited.add(key)
        key = str(models[key]["ref"])
    return key, models.get(key, {}) if isinstance(models.get(key, {}), dict) else {}


def _expected_usd(row, pricing, placeholder):
    stage = row["stage"]
    units = float(row["units"])
    unit_name = row["unit_name"]
    if stage == SUMMARY_STAGE:
        return None
    if stage == "infra_alloc":
        hourly = pricing.get("infra", {}).get("host_hourly_usd")
        throughput = pricing.get("infra", {}).get("measured_queries_per_hour")
        if isinstance(hourly, (int, float)) and isinstance(throughput, (int, float)) and throughput > 0:
            return units * float(hourly) / float(throughput)
        return 0.0 if placeholder else None
    if stage == "ingestion_alloc":
        total = pricing.get("infra", {}).get("ingestion_usd_total")
        lifetime = pricing.get("infra", {}).get("assumed_corpus_queries_lifetime")
        if isinstance(total, (int, float)) and isinstance(lifetime, (int, float)) and lifetime > 0:
            return units * float(total) / float(lifetime)
        return 0.0 if placeholder else None
    if unit_name in {"query/1k", "queries/1k"}:
        section = pricing.get("embeddings" if stage == "embed_query" else "reranker", {})
        rate = section.get("local_compute_usd_per_1k_queries")
        if isinstance(rate, (int, float)):
            return units * float(rate) / 1000
        return 0.0 if placeholder else None
    if row["model"]:
        _, model = _resolve_model(pricing, row["model"])
        input_rate = model.get("input_per_1m_tokens_usd")
        output_rate = model.get("output_per_1m_tokens_usd")
        if isinstance(input_rate, (int, float)) and isinstance(output_rate, (int, float)):
            return (
                int(row["input_tokens"]) * float(input_rate)
                + int(row["output_tokens"]) * float(output_rate)
            ) / 1_000_000
        return 0.0 if placeholder else None
    if units == 0 and int(row["input_tokens"]) == 0 and int(row["output_tokens"]) == 0:
        return 0.0
    stored_unit_price = row["unit_price_usd"]
    if stored_unit_price is not None:
        return units * float(stored_unit_price)
    return 0.0 if placeholder else None


def audit(db_path: Path, pricing_path: Path, *, strict_stages: bool = True) -> tuple[int, int]:
    pricing = load_pricing(pricing_path, enforce=True)
    placeholder = bool(pricing.get("_placeholder_pricing"))
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(ledger)")
        }
        if "route" not in columns:
            # Backward-compatible schema addition for pre-Tier-0 ledgers.
            connection.execute(
                "ALTER TABLE ledger ADD COLUMN route TEXT NOT NULL DEFAULT 'llm'"
            )
            columns.add("route")
        missing_columns = set(LEDGER_COLUMNS) - columns
        if missing_columns:
            raise ValueError(f"ledger schema is missing frozen columns: {sorted(missing_columns)}")
        rows = connection.execute(
            f"SELECT {', '.join(LEDGER_COLUMNS)} FROM ledger ORDER BY created_at, id"
        ).fetchall()
    if not rows:
        raise ValueError(f"No ledger rows found in {db_path}")

    by_turn = defaultdict(list)
    by_conversation = defaultdict(lambda: [0.0, 0.0])
    estimated = 0
    checked = 0
    failures = []
    fx = pricing.get("usd_to_inr")
    for row in rows:
        key = (row["session_id"], row["turn_id"], int(row["shadow"]))
        by_turn[key].append(row)
        if row["stage"] == SUMMARY_STAGE:
            continue
        checked += 1
        estimated += int(row["token_source"] == "estimated")
        expected_usd = _expected_usd(row, pricing, placeholder)
        if expected_usd is None:
            failures.append(f"{row['id']}: cannot determine price for stage={row['stage']} model={row['model']}")
            continue
        expected_inr = expected_usd * float(fx) if isinstance(fx, (int, float)) else 0.0
        if abs(float(row["cost_usd"]) - expected_usd) > USD_TOLERANCE:
            failures.append(f"{row['id']}: USD stored={row['cost_usd']} expected={expected_usd}")
        if abs(float(row["cost_inr"]) - expected_inr) > INR_TOLERANCE:
            failures.append(f"{row['id']}: INR stored={row['cost_inr']} expected={expected_inr}")
        if not int(row["shadow"]):
            aggregate = by_conversation[(row["session_id"], row["profile"])]
            aggregate[0] += float(row["cost_usd"])
            aggregate[1] += float(row["cost_inr"])

    turn_count = 0
    for (session_id, turn_id, shadow), turn_rows in by_turn.items():
        turn_count += 1
        stage_rows = [row for row in turn_rows if row["stage"] != SUMMARY_STAGE]
        present = {row["stage"] for row in stage_rows}
        if strict_stages and present != set(STAGES):
            failures.append(
                f"{session_id}/{turn_id}: missing stages {sorted(set(STAGES) - present)}; "
                f"unexpected {sorted(present - set(STAGES))}"
            )
        summaries = [row for row in turn_rows if row["stage"] == SUMMARY_STAGE]
        if len(summaries) != 1:
            failures.append(f"{session_id}/{turn_id}: expected one turn summary, found {len(summaries)}")
            continue
        expected_usd = sum(float(row["cost_usd"]) for row in stage_rows)
        expected_inr = sum(float(row["cost_inr"]) for row in stage_rows)
        summary = summaries[0]
        if abs(float(summary["cost_usd"]) - expected_usd) > USD_TOLERANCE:
            failures.append(f"{session_id}/{turn_id}: summary USD does not equal stage sum")
        if abs(float(summary["cost_inr"]) - expected_inr) > INR_TOLERANCE:
            failures.append(f"{session_id}/{turn_id}: summary INR does not equal stage sum")

    if failures:
        raise AssertionError("\n".join(failures))
    print(f"Ledger audit passed: {checked} stage rows across {turn_count} turns.")
    print(f"Estimated-token rows: {estimated}/{checked} = {estimated / checked:.1%}")
    if placeholder:
        print("PLACEHOLDER PRICING — NOT REPORTABLE")
        print("Conversation totals: TBD")
    else:
        for (session_id, profile), (usd, inr) in sorted(by_conversation.items()):
            print(f"{session_id} [{profile}]: {fmt_money(inr, usd)}")
    return turn_count, checked


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "out" / "ledger.sqlite")
    parser.add_argument("--pricing", type=Path, default=ROOT / "config" / "pricing.yaml")
    parser.add_argument("--no-strict-stages", action="store_true")
    args = parser.parse_args(argv)
    try:
        audit(args.db, args.pricing, strict_stages=not args.no_strict_stages)
    except (OSError, ValueError, AssertionError) as error:
        print(f"Ledger audit failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
