"""Build or replace one persistent policy-version collection in Chroma."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import ROOT, load_settings
from ParchiAi.ingest import ingest, update_index
from ParchiAi.types import fmt_money


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies-dir", type=Path, default=ROOT / "data" / "policies" / "v1.0")
    parser.add_argument("--persist-dir", type=Path, default=ROOT / "out" / "chroma")
    parser.add_argument("--policy-version")
    parser.add_argument(
        "--source-policy-version",
        help="Existing version whose embeddings may be reused when creating a new version",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Incrementally update chunks by content hash and invalidate dependent cache entries",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=350)
    parser.add_argument("--overlap-tokens", type=int, default=60)
    parser.add_argument("--policy-facts-db", type=Path)
    parser.add_argument("--cost-output", type=Path)
    parser.add_argument("--pricing-path", type=Path)
    args = parser.parse_args()
    policy_version = args.policy_version or str(
        load_settings().get("policy_version", "v1.0")
    )
    if args.update:
        report = update_index(
            args.policies_dir,
            persist_dir=args.persist_dir,
            policy_version=policy_version,
            source_policy_version=args.source_policy_version,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
            pricing_path=args.pricing_path,
            policy_facts_db_path=args.policy_facts_db,
            cost_output_path=args.cost_output,
        )
        print(
            f"Updated {report['collection']}: "
            f"{report['chunks_reembedded']}/{report['chunks_total']} chunks re-embedded"
        )
        print(
            f"Unchanged: {report['chunks_unchanged']}; "
            f"changed: {report['chunks_changed']}; added: {report['chunks_added']}; "
            f"removed: {report['chunks_removed']}"
        )
        for change in report.get("rule_changes") or []:
            print(
                f"Rule change detected: {change.get('document')} "
                f"§{change.get('section')} ({change.get('change_type')})"
            )
        print(f"Cache entries invalidated: {report['cache_entries_invalidated']}")
        print(f"Update allocation: {report['cost_display']}")
        if not report["pricing_reportable"]:
            print(report["pricing_notice"] or "PLACEHOLDER PRICING — NOT REPORTABLE")
        print(f"Cost detail: {report['update_cost_path']}")
        return 0

    report = ingest(
        args.policies_dir,
        persist_dir=args.persist_dir,
        policy_version=policy_version,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        policy_facts_db_path=args.policy_facts_db,
        cost_output_path=args.cost_output,
        pricing_path=args.pricing_path,
    )
    print(f"Built {report['collection']}: {report['chunk_count']} chunks")
    print(f"Structured policy facts: {report['policy_fact_count']}")
    print(f"Policy facts database: {report['policy_facts_db']}")
    if isinstance(report["host_cost_usd"], (int, float)):
        # Convert only when a real FX price exists.
        from ParchiAi.config import load_pricing
        pricing = load_pricing(enforce=False)
        fx = pricing.get("usd_to_inr")
        if isinstance(fx, (int, float)):
            print(f"Ingestion infrastructure cost: {fmt_money(report['host_cost_usd'] * fx, report['host_cost_usd'])}")
        else:
            print("Ingestion infrastructure cost: TBD (USD/INR price is TBD)")
    else:
        print("Ingestion infrastructure cost: TBD (host hourly rate is TBD)")
    print(f"Embedding tokens: {report['embedding_tokens']}")
    print(f"Wall time: {report['wall_seconds']:.3f}s")
    print(f"Cost detail: {report['ingestion_cost_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
