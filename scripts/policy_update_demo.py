"""Demonstrate a policy edit on an isolated copy without touching the corpus."""
from __future__ import annotations

import hashlib
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

QUESTION = "What is the hotel cap for L3 in Mumbai?"
OLD_VERSION = "v1.0"
NEW_VERSION = "v1.1"
OLD_RULE = "₹7,000 for L3"
NEW_RULE = "₹7,100 for L3"


def _corpus_hashes(corpus: Path) -> dict[str, str]:
    return {
        str(path.relative_to(corpus)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(corpus.rglob("*"))
        if path.is_file()
    }


def _temp_root() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        preferred = Path(local_app_data) / "Temp" / "opencode"
    else:
        preferred = Path(tempfile.gettempdir()) / "opencode"
    preferred.mkdir(parents=True, exist_ok=True)
    return preferred


def run_demo() -> list[str]:
    source_corpus = ROOT / "data" / "policies" / OLD_VERSION
    original_hashes = _corpus_hashes(source_corpus)
    pricing_path = ROOT / "tests" / "b_pricing_fixture.yaml"
    output: list[str] = []

    with tempfile.TemporaryDirectory(
        prefix="parchia-policy-update-", dir=_temp_root()
    ) as temporary:
        tmp = Path(temporary)
        corpus = tmp / "policies"
        shutil.copytree(source_corpus, corpus)
        rule_path = corpus / "03_accommodation.md"
        text = rule_path.read_text(encoding="utf-8")
        if text.count(OLD_RULE) != 1:
            raise RuntimeError("Expected one L3 Tier-1 hotel cap in the copied policy")

        # All persistent state and outputs are redirected to this temporary tree.
        env_values = {
            "STAGES": "fake",
            "PARCHIAI_EMBEDDING_BACKEND": "hash",
            "PARCHIAI_PRICING_PATH": str(pricing_path),
            "PARCHIAI_CACHE_BACKEND": "sqlite",
            "PARCHIAI_CACHE_DB": str(tmp / "cache.sqlite"),
            "PARCHIAI_POLICY_FACTS_DB": str(tmp / "policy_facts.sqlite"),
            "PARCHIAI_SESSION_DB": str(tmp / "sessions.sqlite"),
            "PARCHIAI_LEDGER_DB": str(tmp / "ledger.sqlite"),
        }
        previous = {key: os.environ.get(key) for key in env_values}
        os.environ.update(env_values)
        retrieve_module = None
        try:
            from ParchiAi import (
                cache, context, llm, memory, rerank, retrieve, rewrite, route,
                verify,
            )
            retrieve_module = retrieve
            from ParchiAi.ingest import ingest, split_policy_file, update_index

            persist_dir = tmp / "chroma"
            facts_db = tmp / "policy_facts.sqlite"
            cache_db = tmp / "cache.sqlite"
            cache.configure_cache("sqlite", db_path=cache_db)

            ingest(
                corpus,
                persist_dir=persist_dir,
                policy_version=OLD_VERSION,
                pricing_path=pricing_path,
                policy_facts_db_path=facts_db,
                cost_output_path=tmp / "initial_ingestion_cost.json",
            )
            source_chunks = split_policy_file(
                rule_path, policy_version=OLD_VERSION
            )
            dependent_chunk = next(
                chunk for chunk in source_chunks
                if chunk.metadata["section_number"] == "3.2"
                and OLD_RULE in chunk.text
            )
            vector = llm.embed([QUESTION])[0]
            old_scope = {
                "policy_version": OLD_VERSION,
                "profile": "optimized",
                "grade": "L3",
                "city_tier": "Tier-1",
                "intent_bucket": "accommodation",
                "cache_similarity": 0.95,
            }
            unrelated_scope = {
                **old_scope,
                "intent_bucket": "meal",
            }
            cache.store(
                old_scope,
                vector,
                {
                    "answer": "OLD CACHED ANSWER: ₹7,000",
                    "citations": ["03_accommodation.md §3.2"],
                },
                None,
                verified=True,
                source_chunk_ids=[dependent_chunk.id],
            )
            cache.store(
                unrelated_scope,
                vector,
                {
                    "answer": "Unrelated cached answer",
                    "citations": ["04_meals.md §4.1"],
                },
                None,
                verified=True,
                source_chunk_ids=["unrelated-meals-chunk"],
            )
            if cache.lookup(old_scope, vector, None) is None:
                raise RuntimeError("Demo setup failed to seed the old cached answer")

            rule_path.write_text(
                text.replace(OLD_RULE, NEW_RULE), encoding="utf-8"
            )
            update = update_index(
                corpus,
                persist_dir=persist_dir,
                policy_version=NEW_VERSION,
                source_policy_version=OLD_VERSION,
                pricing_path=pricing_path,
                policy_facts_db_path=facts_db,
                cost_output_path=tmp / "update_cost.json",
            )
            cache.configure_cache("sqlite", db_path=cache_db)
            stale_hit = cache.lookup(old_scope, vector, None)
            unrelated_hit = cache.lookup(unrelated_scope, vector, None)

            retrieve.configure_retriever(persist_dir)
            session_id = "policy-update-demo"
            memory.create_session(
                session_id=session_id,
                grade="L3",
                home_city="Mumbai",
                policy_version=NEW_VERSION,
                db_path=tmp / "sessions.sqlite",
            )
            from ParchiAi.pipeline import run_turn
            from types import SimpleNamespace

            def no_live_generation(*_args, **_kwargs):
                raise RuntimeError("Tier-0 did not answer; live generation is disabled")

            stages = SimpleNamespace(
                cache=cache,
                context=context,
                generate=SimpleNamespace(generate=no_live_generation),
                rerank=rerank,
                retrieve=retrieve,
                rewrite=rewrite,
                route=route,
                verify=verify,
            )
            turn = run_turn(session_id, QUESTION, "optimized", stages=stages)
            if "₹7,100" not in turn.answer:
                raise RuntimeError("Updated Tier-0 answer did not use the new policy fact")
            if "Policy version used: v1.1." not in turn.answer:
                raise RuntimeError("Answer did not identify the policy version used")
            if turn.cache_hit or stale_hit is not None:
                raise RuntimeError("A stale cached answer was served after the update")
            if unrelated_hit is None:
                raise RuntimeError("An unrelated cache entry was incorrectly invalidated")
            if _corpus_hashes(source_corpus) != original_hashes:
                raise RuntimeError("The real policy corpus changed during the demo")

            fraction = (
                update["chunks_reembedded"] / update["chunks_total"]
                if update["chunks_total"] else 0.0
            )
            output.extend([
                "Policy update demo — temporary corpus copy; fake/test-only run.",
                (
                    f"Chunks re-embedded: {update['chunks_reembedded']} / "
                    f"{update['chunks_total']} ({fraction:.1%}); "
                    f"unchanged vectors reused: {update['chunks_reused']}."
                ),
                f"Cache entries invalidated: {update['cache_entries_invalidated']}.",
                "Unrelated cache entry survived: yes.",
                (
                    f"Update allocation: {update['cost_display']} "
                    "(TEST-ONLY — NOT REPORTABLE; fixture prices and measured host time)."
                ),
                (
                    "Unrounded test allocation from the same measured formula: "
                    f"₹{update['total_cost_inr']:.8f} "
                    f"(${update['total_cost_usd']:.10f})."
                ),
                f"New answer: {turn.answer}",
                "Stale cache hit: no; the old dependent answer misses and the new answer is Tier-0 grounded.",
                "Real corpus untouched: yes.",
            ])
            for change in update.get("rule_changes") or []:
                output.append(
                    f"Detected rule change: {change.get('document')} "
                    f"§{change.get('section')} ({change.get('change_type')})."
                )
                output.extend(
                    f"  {line}" for line in change.get("diff", [])
                )
        finally:
            if retrieve_module is not None:
                try:
                    retrieve_module.close_retriever()
                except Exception:
                    pass
            gc.collect()
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return output


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        for line in run_demo():
            print(line)
    except Exception as exc:
        print(
            f"Policy update demo failed: {type(exc).__name__}: {exc}. "
            "Temporary state was cleaned up."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
