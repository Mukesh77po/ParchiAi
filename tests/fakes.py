"""OWNER: B — deterministic pipeline-stage fakes with production signatures."""
from __future__ import annotations

from types import SimpleNamespace

from ParchiAi.types import (
    CacheHit,
    Chunk,
    GenResult,
    PromptBundle,
    RouteDecision,
    VerifyResult,
)


def _record(ledger, stage: str) -> None:
    if ledger is not None and hasattr(ledger, "record"):
        ledger.record(stage=stage, model=None, input_tokens=0, output_tokens=0,
                      units=0, unit_name="n/a", token_source="n/a")


def cache_lookup(scope, query_vec, ledger):
    _record(ledger, "cache_lookup")
    return None


def cache_store(scope, query_vec, answer, ledger):
    _record(ledger, "cache_lookup")


def rewrite(query, entities, ledger):
    _record(ledger, "rewrite")
    return query


def retrieve(query, policy_version, top_k, ledger):
    _record(ledger, "retrieve")
    return [Chunk(
        text="Fake policy evidence. [fixture.md §1.1]",
        metadata={"policy_version": policy_version, "file": "fixture.md",
                  "section_number": "1.1"},
        score=1.0,
        id="fake-1",
    )][:top_k]


def rerank(query, chunks, keep, ledger):
    _record(ledger, "rerank")
    return chunks[:keep]


def assemble(profile, entities, summary, history, chunks, ledger):
    _record(ledger, "context_compress")
    return PromptBundle(
        system="Answer only from supplied evidence.",
        messages=[{"role": "user", "content": "What does the fixture policy say?"}],
        chunks=chunks,
        entities=entities or {},
    )


def decide(profile, signals):
    return RouteDecision(model_ref="fake", escalated=False)


def generate(bundle, model_ref, ledger):
    _record(ledger, "generate")
    return GenResult(
        answer="Fake policy answer. [fixture.md §1.1]",
        usage={"prompt_tokens": 10, "completion_tokens": 8},
        model="fake",
        token_source="provider",
    )


def check(answer, bundle, ledger):
    _record(ledger, "verify")
    return VerifyResult(
        answer=answer,
        citations=["fixture.md §1.1"],
        refused=False,
        passed=True,
    )


def fake_stages():
    """Return an injectable namespace whose submodules match pipeline contracts."""
    return SimpleNamespace(
        cache=SimpleNamespace(lookup=cache_lookup, store=cache_store),
        rewrite=SimpleNamespace(rewrite=rewrite),
        retrieve=SimpleNamespace(retrieve=retrieve),
        rerank=SimpleNamespace(rerank=rerank),
        context=SimpleNamespace(assemble=assemble),
        route=SimpleNamespace(decide=decide),
        generate=SimpleNamespace(generate=generate),
        verify=SimpleNamespace(check=check),
    )
