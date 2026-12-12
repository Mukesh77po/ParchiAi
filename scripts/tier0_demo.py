"""Run a five-turn, isolated Tier-0 routing demo using a temporary hash index."""
from __future__ import annotations

import os
import sys
import tempfile
import gc
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ParchiAi import cache, memory, pipeline, retrieve
from ParchiAi.ingest import ingest
from ParchiAi.types import fmt_money
from tests.fakes import fake_stages

FIXTURE_PRICING = ROOT / "tests" / "b_pricing_fixture.yaml"
MESSAGES = (
    "What is the hotel cap for L3 in Bengaluru?",
    "What is the hotel cap if I add an extra night in Bengaluru?",
    "What is the full-day meal per diem for L3 in Bengaluru?",
    "Can I claim a meal if it is included in the hotel rate in Bengaluru?",
    "What is the hotel cap for L3 in Bengaluru?",
)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    temp_root = Path(tempfile.gettempdir()) / "opencode"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="parchia-tier0-",
        dir=temp_root,
        ignore_cleanup_errors=True,
    ) as temporary:
        work = Path(temporary)
        env = {
            "ALLOW_PLACEHOLDER_PRICING": "1",
            "OFFLINE": "1",
            "STAGES": "fake",
            "PARCHIAI_EMBEDDING_BACKEND": "hash",
            "PARCHIAI_PRICING_PATH": str(FIXTURE_PRICING),
            "PARCHIAI_SESSION_DB": str(work / "sessions.sqlite"),
            "PARCHIAI_LEDGER_DB": str(work / "ledger.sqlite"),
            "PARCHIAI_POLICY_FACTS_DB": str(work / "policy_facts.sqlite"),
            "PARCHIAI_CACHE_DB": str(work / "cache.sqlite"),
            "PARCHIAI_CACHE_BACKEND": "sqlite",
        }
        os.environ.update(env)
        cache.configure_cache("sqlite", db_path=work / "cache.sqlite")
        indexed = ingest(
            ROOT / "data" / "policies" / "v1.0",
            persist_dir=work / "chroma",
            policy_version="v1.0",
            pricing_path=FIXTURE_PRICING,
            policy_facts_db_path=work / "policy_facts.sqlite",
            cost_output_path=work / "ingestion_cost.json",
        )
        retrieve.configure_retriever(work / "chroma")
        memory.create_session(
            "tier0-demo",
            grade="L3",
            home_city="Bengaluru",
            policy_version="v1.0",
            db_path=work / "sessions.sqlite",
        )
        stages = fake_stages()
        stages.retrieve = SimpleNamespace(retrieve=retrieve.retrieve)

        tier0_count = 0
        normal_count = 0
        failures = []
        for turn_index, message in enumerate(MESSAGES, 1):
            result = pipeline.run_turn(
                "tier0-demo", message, "optimized", stages=stages
            )
            route = result.route
            tier0_count += int(route == "tier0")
            normal_count += int(route != "tier0")
            generation = next(
                (row for row in result.stage_costs if row.stage == "generate"),
                None,
            )
            generation_cost = generation.cost_inr if generation else 0.0
            generation_tokens = (
                generation.input_tokens + generation.output_tokens
                if generation else 0
            )
            citations = "; ".join(result.citations) or "none"
            cost_display = fmt_money(
                generation_cost,
                generation.cost_usd if generation else 0.0,
            )
            print(
                f"turn={turn_index} route={route} generation_tokens={generation_tokens} "
                f"generation_cost={cost_display} citations={citations}"
            )
            if route == "tier0":
                if generation_tokens != 0 or generation_cost != 0:
                    failures.append(f"turn {turn_index}: Tier-0 generation was not zero-token/zero-cost")
                if not result.citations or f"[{result.citations[0]}]" not in result.answer:
                    failures.append(f"turn {turn_index}: Tier-0 citation missing from answer")
            if turn_index in {1, 3, 5} and route == "tier0":
                print(f"  answer={result.answer}")
        print(
            f"five-turn summary: tier0={tier0_count}, normal={normal_count}, "
            f"structured_facts={indexed['policy_fact_count']}"
        )
        retrieve._collections.clear()
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except (ImportError, AttributeError):
            pass
        gc.collect()
        if not tier0_count or failures:
            print("Tier-0 demo check failed: " + "; ".join(failures or ["no Tier-0 turns"]))
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
