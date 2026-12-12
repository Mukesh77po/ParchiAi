"""Create clearly labelled MODELLED monthly cost scenarios.

Hosts per profile and volume are:
    hosts = ceil(monthly_conversations / (measured_queries_per_hour * 730 * utilisation))

Monthly product cost uses measured, non-shadow ledger stages excluding the
per-turn infra_alloc row (infrastructure is added as stepped host capacity).
ingestion_alloc remains in product cost. All outputs carry their assumptions.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import PRICING_PATH, load_pricing
from ParchiAi.stats import bootstrap_mean_interval
from ParchiAi.types import fmt_money

DEFAULT_LEDGER = ROOT / "out" / "ledger.sqlite"
DEFAULT_INFRA = ROOT / "out" / "infra_measured.json"
DEFAULT_OUTPUT = ROOT / "out" / "scale_model.json"
VOLUMES = (1000, 10000, 100000)
HOURS_PER_MONTH = 730.0


def _conversation_product_costs(db_path: Path) -> dict[str, list[dict[str, float]]]:
    if not db_path.exists():
        return {}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ledger'"
        ).fetchone()
        if not exists:
            return {}
        rows = connection.execute(
            """SELECT session_id, profile, stage, cost_usd, cost_inr
               FROM ledger WHERE shadow=0 AND stage <> 'turn_summary'"""
        ).fetchall()
    totals: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        # The monthly host model adds the measured host bill separately.
        if row["stage"] == "infra_alloc":
            continue
        key = (str(row["session_id"]), str(row["profile"]))
        totals[key][0] += float(row["cost_usd"])
        totals[key][1] += float(row["cost_inr"])
    result: dict[str, list[dict[str, float]]] = defaultdict(list)
    for (_, profile), (usd, inr) in totals.items():
        result[profile].append({"cost_usd": usd, "cost_inr": inr})
    return dict(result)


def _mean(values: list[dict[str, float]]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "cost_usd": sum(row["cost_usd"] for row in values) / len(values),
        "cost_inr": sum(row["cost_inr"] for row in values) / len(values),
    }


def _throughput_by_profile(infra: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for measurement in (infra.get("measurements") or {}).values():
        for profile, values in (measurement.get("profile_throughput") or {}).items():
            qph = values.get("queries_per_hour")
            if isinstance(qph, (int, float)) and qph > 0:
                result[profile] = max(float(qph), result.get(profile, 0.0))
    if not result:
        qph = infra.get("recommended_queries_per_hour")
        if isinstance(qph, (int, float)) and qph > 0:
            result = {"baseline": float(qph), "optimized": float(qph)}
    return result


def build_scale_model(
    ledger_path: Path,
    infra_path: Path,
    pricing_path: Path,
    *,
    conversations_per_employee: float = 20.0,
    utilization: float = 0.70,
    hours_per_month: float = HOURS_PER_MONTH,
) -> dict[str, Any]:
    if conversations_per_employee <= 0:
        raise ValueError("conversations_per_employee must be positive")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    if hours_per_month <= 0:
        raise ValueError("hours_per_month must be positive")

    pricing = load_pricing(pricing_path, enforce=False)
    infra = json.loads(infra_path.read_text(encoding="utf-8")) if infra_path.exists() else {}
    profile_costs = _conversation_product_costs(ledger_path)
    baseline_ref = (
        "baseline_mid" if profile_costs.get("baseline_mid")
        else "baseline" if profile_costs.get("baseline")
        else "baseline_frontier" if profile_costs.get("baseline_frontier")
        else None
    )
    baseline_cost = _mean(profile_costs.get(baseline_ref, [])) if baseline_ref else None
    optimized_cost = _mean(profile_costs.get("optimized", []))
    throughput = _throughput_by_profile(infra)
    if baseline_ref == "baseline_mid" and "baseline_mid" not in throughput:
        throughput["baseline_mid"] = throughput.get("baseline", 0.0)
    if baseline_ref == "baseline_frontier" and "baseline_frontier" not in throughput:
        throughput["baseline_frontier"] = throughput.get("baseline", 0.0)
    host_hourly = pricing.get("infra", {}).get("host_hourly_usd")
    fx = pricing.get("usd_to_inr")
    pricing_reportable = not bool(
        pricing.get("_placeholder_pricing") or pricing.get("test_only")
    )
    infra_reportable = bool(infra.get("reportable"))
    reportable = (
        pricing_reportable
        and infra_reportable
        and baseline_cost is not None
        and optimized_cost is not None
        and isinstance(host_hourly, (int, float))
        and isinstance(fx, (int, float))
    )

    scenarios: dict[str, Any] = {}
    profile_sources = {
        "baseline": (baseline_ref, baseline_cost),
        "optimized": ("optimized", optimized_cost),
    }
    for name, (source_profile, product_cost) in profile_sources.items():
        qph = throughput.get(source_profile or "", 0.0)
        if not qph:
            qph = throughput.get("baseline", 0.0) if name == "baseline" else throughput.get("optimized", 0.0)
        rows = []
        product_samples = profile_costs.get(source_profile or "", [])
        for volume in VOLUMES:
            if (
                not reportable
                or product_cost is None
                or not qph
            ):
                rows.append({
                    "monthly_conversations": volume,
                    "employees_at_assumption": math.ceil(volume / conversations_per_employee),
                    "queries_per_hour_per_host": "TBD",
                    "monthly_capacity_per_host": "TBD",
                    "hosts_needed": "TBD",
                    "infrastructure_cost_usd": "TBD",
                    "product_cost_usd": "TBD",
                    "monthly_cost_usd": "TBD",
                    "monthly_cost_inr": "TBD",
                    "cost_per_conversation_usd": "TBD",
                    "cost_per_conversation_inr": "TBD",
                    "cost_per_conversation_usd_ci95": "TBD",
                    "cost_per_conversation_inr_ci95": "TBD",
                })
                continue
            capacity_per_host = qph * hours_per_month * utilization
            hosts = max(1, math.ceil(volume / capacity_per_host))
            infrastructure_usd = hosts * float(host_hourly) * hours_per_month
            product_usd = float(product_cost["cost_usd"]) * volume
            monthly_usd = infrastructure_usd + product_usd
            monthly_inr = monthly_usd * float(fx)
            per_conversation_usd_samples = [
                row["cost_usd"] + infrastructure_usd / volume
                for row in product_samples
            ]
            ci_usd = bootstrap_mean_interval(per_conversation_usd_samples)
            ci_inr = bootstrap_mean_interval(
                [value * float(fx) for value in per_conversation_usd_samples]
            )
            rows.append({
                "monthly_conversations": volume,
                "employees_at_assumption": math.ceil(volume / conversations_per_employee),
                "queries_per_hour_per_host": qph,
                "monthly_capacity_per_host": capacity_per_host,
                "hosts_needed": hosts,
                "infrastructure_cost_usd": infrastructure_usd,
                "product_cost_usd": product_usd,
                "monthly_cost_usd": monthly_usd,
                "monthly_cost_inr": monthly_inr,
                "cost_per_conversation_usd": monthly_usd / volume,
                "cost_per_conversation_inr": monthly_inr / volume,
                "cost_per_conversation_usd_ci95": (
                    {"low": ci_usd[0], "high": ci_usd[1]} if ci_usd else "TBD"
                ),
                "cost_per_conversation_inr_ci95": (
                    {"low": ci_inr[0], "high": ci_inr[1]} if ci_inr else "TBD"
                ),
            })
        scenarios[name] = {
            "source_profile": source_profile if product_cost is not None else "TBD",
            "measured_product_cost_per_conversation": product_cost or "TBD",
            "measured_queries_per_hour": qph or "TBD",
            "volumes": rows,
        }

    result = {
        "label": "MODELLED",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reportable": reportable,
        "status": "MODELLED" if reportable else "MODELLED — INPUTS TBD/NOT REPORTABLE",
        "assumptions": {
            "conversations_per_employee_per_month": conversations_per_employee,
            "host_utilization": utilization,
            "hours_per_month": hours_per_month,
            "monthly_capacity_formula": "measured_queries_per_hour * hours_per_month * utilization",
            "hosts_formula": "ceil(monthly_conversations / monthly_capacity_per_host), minimum 1",
            "product_cost_excludes_stage": "infra_alloc (host infrastructure is added as stepped hosts)",
            "ingestion_alloc_included": True,
            "throughput_source": str(infra_path),
            "ledger_source": str(ledger_path),
            "pricing_source": str(pricing_path),
            "baseline_model": (
                pricing.get("models", {}).get(
                    "baseline_frontier" if baseline_ref == "baseline_frontier" else "large", {}
                ).get("model", "TBD")
                if baseline_ref else "TBD"
            ),
        },
        "scenarios": scenarios,
    }
    return result


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--infra", type=Path, default=DEFAULT_INFRA)
    parser.add_argument("--pricing", type=Path, default=PRICING_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--conversations-per-employee", type=float, default=20.0)
    parser.add_argument("--utilization", type=float, default=0.70)
    parser.add_argument("--hours-per-month", type=float, default=HOURS_PER_MONTH)
    args = parser.parse_args(argv)
    try:
        model = build_scale_model(
            args.ledger,
            args.infra,
            args.pricing,
            conversations_per_employee=args.conversations_per_employee,
            utilization=args.utilization,
            hours_per_month=args.hours_per_month,
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Scale model failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(model["status"])
    for profile, details in model["scenarios"].items():
        print(f"{profile} source: {details['source_profile']}; qph/host: {details['measured_queries_per_hour']}")
        for row in details["volumes"]:
            if row["monthly_cost_inr"] == "TBD":
                print(
                    f"  {row['monthly_conversations']:,}/month: hosts TBD, "
                    "monthly cost TBD, cost/conversation TBD"
                )
            else:
                per_conversation = fmt_money(
                    row["cost_per_conversation_inr"], row["cost_per_conversation_usd"]
                )
                ci_inr = row.get("cost_per_conversation_inr_ci95")
                ci_usd = row.get("cost_per_conversation_usd_ci95")
                if isinstance(ci_inr, dict) and isinstance(ci_usd, dict):
                    per_conversation += (
                        f" (95% bootstrap CI "
                        f"{fmt_money(ci_inr['low'], ci_usd['low'])}–"
                        f"{fmt_money(ci_inr['high'], ci_usd['high'])})"
                    )
                monthly = fmt_money(row["monthly_cost_inr"], row["monthly_cost_usd"])
                print(
                    f"  {row['monthly_conversations']:,}/month: "
                    f"{row['hosts_needed']} hosts, {monthly}, {per_conversation}/conversation"
                )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
