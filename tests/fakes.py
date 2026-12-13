"""OWNER: B — deterministic fake pipeline stages; no network/model dependency."""
from __future__ import annotations

import re
from types import SimpleNamespace

from ParchiAi import cache
from ParchiAi.types import (
    Chunk,
    GenResult,
    PromptBundle,
    RouteDecision,
    VerifyResult,
)


HOTEL_CAPS = {
    ("Tier-1", "L1"): 4500,
    ("Tier-1", "L2"): 4500,
    ("Tier-1", "L3"): 7000,
    ("Tier-1", "L4"): 10000,
    ("Tier-2", "L1"): 3000,
    ("Tier-2", "L2"): 3000,
    ("Tier-2", "L3"): 4500,
    ("Tier-2", "L4"): 6500,
    ("Tier-3", "L1"): 2000,
    ("Tier-3", "L2"): 2000,
    ("Tier-3", "L3"): 3000,
    ("Tier-3", "L4"): 4000,
}
MEAL_PER_DIEM = {
    ("Tier-1", "L1"): 1200, ("Tier-1", "L2"): 1200,
    ("Tier-1", "L3"): 1600, ("Tier-1", "L4"): 2000,
    ("Tier-2", "L1"): 900, ("Tier-2", "L2"): 900,
    ("Tier-2", "L3"): 1200, ("Tier-2", "L4"): 1500,
    ("Tier-3", "L1"): 700, ("Tier-3", "L2"): 700,
    ("Tier-3", "L3"): 900, ("Tier-3", "L4"): 1100,
}


def _record(ledger, stage: str, *, model=None, input_tokens=0, output_tokens=0,
            cache_hit=False, meta=None) -> None:
    if ledger is not None and hasattr(ledger, "record"):
        ledger.record(
            stage=stage,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            units=input_tokens + output_tokens,
            unit_name="tokens" if model else "n/a",
            cache_hit=cache_hit,
            token_source="estimated" if model else "n/a",
            meta=meta or {},
        )


def cache_lookup(scope, query_vec, ledger):
    return cache.lookup(scope, query_vec, ledger)


def cache_store(scope, query_vec, answer, ledger, **kwargs):
    cache.store(scope, query_vec, answer, ledger, **kwargs)


def rewrite(query, entities, ledger):
    _record(ledger, "rewrite", model="small", input_tokens=8, output_tokens=6)
    return query


def _chunk(text: str, filename: str, section: str, chunk_id: str) -> Chunk:
    return Chunk(
        text=text,
        metadata={
            "policy_version": "v1.0",
            "file": filename,
            "section_number": section,
        },
        score=1.0,
        id=chunk_id,
    )


def retrieve(query, policy_version, top_k, ledger):
    _record(ledger, "embed_query")
    _record(ledger, "retrieve", meta={"fake": True})
    lowered = query.casefold()
    if "pet" in lowered or "traffic fine" in lowered:
        return []
    if any(term in lowered for term in ("weekend", "extra night", "airfare")):
        text = (
            "A weekend night is allowed only when adding that night lowers the "
            "total airfare compared with returning before the weekend, and the "
            "employee has manager approval before booking. "
            "[03_accommodation.md §3.2]"
        )
        return [_chunk(text, "03_accommodation.md", "3.2", "fake-weekend")][:top_k]
    if any(term in lowered for term in ("meal", "meals", "dinner", "lunch", "food")):
        return [_chunk(
            "Meal per diem is based on city tier and grade. Tier-1 L3 receives "
            "₹1,600 for a full travel day. [04_meals.md §4.1]",
            "04_meals.md", "4.1", "fake-meals",
        )][:top_k]
    if any(term in lowered for term in ("hotel", "accommodation", "lodging", "room", "cap")):
        return [_chunk(
            "Tier-1 hotel caps per eligible night are ₹4,500 for L1/L2, "
            "₹7,000 for L3, and ₹10,000 for L4. [03_accommodation.md §3.2]",
            "03_accommodation.md", "3.2", "fake-hotel",
        )][:top_k]
    # Unknown/non-policy chat must not echo a generic index paragraph as if it
    # answered the request. The pipeline will fail closed with a coverage refusal.
    return []


def rerank(query, chunks, keep, ledger):
    _record(ledger, "rerank")
    return chunks[:keep]


def assemble(profile, entities, summary, history, chunks, ledger):
    _record(ledger, "context_compress")
    query = ""
    if history:
        query = str(history[-1].get("content", ""))
    return PromptBundle(
        system="Answer only from supplied Northwind policy evidence.",
        messages=list(history or []),
        chunks=chunks,
        entities=entities or {},
        meta={
            "query": query,
            "summary": summary or "",
            "citations": [
                f"{chunk.metadata.get('file')} §{chunk.metadata.get('section_number')}"
                for chunk in chunks
            ],
        },
    )


def decide(profile, signals):
    return RouteDecision(model_ref="fake", escalated=False, reasons=[])


def _extract_city_tier(entities):
    return entities.get("city_tier") or "Tier-1"


def generate(bundle, model_ref, ledger):
    _record(ledger, "generate", model="fake", input_tokens=32, output_tokens=22)
    query = str(bundle.meta.get("query", ""))
    lowered = query.casefold()
    entities = bundle.entities or {}
    grade = str(entities.get("grade") or "L3").upper()
    tier = _extract_city_tier(entities)
    citations = bundle.meta.get("citations") or []
    citation_text = " ".join(f"[{item}]" for item in citations)

    if "weekend" in lowered or "extra night" in lowered:
        answer = (
            "A weekend night is allowed only if adding it lowers the total airfare "
            "compared with returning before the weekend, and you have manager "
            f"approval before booking. {citation_text}"
        )
    elif any(term in lowered for term in ("meal", "meals", "dinner", "lunch")):
        amount = MEAL_PER_DIEM.get((tier, grade), 1600)
        answer = (
            f"For {tier} and {grade}, the meal per diem is ₹{amount:,} per full "
            f"travel day. {citation_text}"
        )
    elif any(term in lowered for term in ("hotel", "accommodation", "lodging", "room", "cap")):
        amount = HOTEL_CAPS.get((tier, grade), 7000)
        answer = (
            f"The hotel cap for {tier} and {grade} is ₹{amount:,} per eligible "
            f"night. {citation_text}"
        )
    else:
        answer = f"According to the supplied policy: {bundle.chunks[0].text} {citation_text}".strip()
    return GenResult(
        answer=answer,
        usage={"prompt_tokens": 32, "completion_tokens": 22},
        model="fake",
        token_source="estimated",
    )


def check(answer, bundle, ledger):
    _record(ledger, "verify")
    if bundle.meta.get("low_confidence") or not bundle.chunks:
        nearest = bundle.meta.get("nearest_sections") or []
        citations = [
            str(item).strip("[]") if not isinstance(item, dict)
            else f"{item.get('file', item.get('doc_id', 'policy'))} §{item.get('section_number', 'unknown')}"
            for item in nearest
        ]
        rendered = "; ".join(f"[{citation}]" for citation in citations)
        return VerifyResult(
            answer=(
                "Not covered in the current policy (v1.0). "
                "I couldn't find this information in the official policy. "
                f"Nearest sections: {rendered}."
            ),
            citations=citations,
            refused=True,
            passed=True,
            reasons=["low_retrieval_confidence"],
        )
    citations = list(bundle.meta.get("citations") or [])
    valid = bool(citations) and all(
        f"[{citation}]" in answer for citation in citations
    )
    return VerifyResult(
        answer=answer,
        citations=citations,
        refused=False,
        passed=valid,
        reasons=[] if valid else ["fake verifier: citation missing"],
    )


def fake_stages(
    *, cache_module=None, retrieve_fn=None, generate_fn=None, verify_fn=None
):
    """Return an injectable namespace; cache defaults to the real local backend."""
    cache_module = cache_module or cache
    return SimpleNamespace(
        cache=SimpleNamespace(lookup=cache_module.lookup, store=cache_module.store),
        rewrite=SimpleNamespace(rewrite=rewrite),
        retrieve=SimpleNamespace(retrieve=retrieve_fn or retrieve),
        rerank=SimpleNamespace(rerank=rerank),
        context=SimpleNamespace(assemble=assemble),
        route=SimpleNamespace(decide=decide),
        generate=SimpleNamespace(generate=generate_fn or generate),
        verify=SimpleNamespace(check=verify_fn or check),
    )
