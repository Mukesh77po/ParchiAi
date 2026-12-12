"""OWNER: A — answer generation through the recorded LLM wrapper."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from typing import Any

from ParchiAi.config import ROOT, load_pricing
from ParchiAi.llm import ChatResponse, FakeLLM, _estimate_tokens, chat
from ParchiAi.types import GenResult, PromptBundle

logger = logging.getLogger(__name__)
_configured_llm: Any = None


def configure_generator(llm: Any = None) -> None:
    """Inject a FakeLLM or another compatible test client; None restores default."""
    global _configured_llm
    _configured_llm = llm


def _citation(chunk) -> str:
    metadata = chunk.metadata or {}
    return f"[{metadata.get('file') or metadata.get('doc_id') or 'policy'} §{metadata.get('section_number') or 'unknown'}]"


def _fake_extractive_answer(bundle: PromptBundle) -> str:
    user_query = " ".join(
        str(message.get("content", ""))
        for message in bundle.messages
        if message.get("role") == "user"
    ).casefold()
    grade = str(bundle.entities.get("grade") or "").upper()
    query_terms = set(re.findall(r"[a-z0-9]+", user_query))
    candidates: list[tuple[float, str, Any]] = []
    for chunk in bundle.chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text.strip()):
            if not sentence:
                continue
            terms = set(re.findall(r"[a-z0-9]+", sentence.casefold()))
            score = len(query_terms & terms) / max(1, len(query_terms))
            if grade and grade.casefold() in sentence.casefold():
                score += 1.0
            if "tier-1" in user_query and "tier-1" in sentence.casefold():
                score += 1.0
            candidates.append((score, sentence.strip(), chunk))
    if not candidates:
        return "Not covered in the retrieved policy evidence."
    grade_candidates = [
        candidate for candidate in candidates
        if grade and re.search(rf"\b{re.escape(grade)}\b", candidate[1], re.IGNORECASE)
    ]
    if grade_candidates:
        candidates = grade_candidates
    _, sentence, chunk = max(candidates, key=lambda item: item[0])
    # Citation is appended to the extracted sentence; the source text remains
    # unchanged, making this fake deterministic and easy to ground.
    return f"{sentence.rstrip().rstrip('.!?')} {_citation(chunk)}."


def _messages(bundle: PromptBundle) -> list[dict[str, str]]:
    messages = [
        {"role": str(message.get("role", "user")),
         "content": str(message.get("content", ""))}
        for message in bundle.messages
    ]
    if not any(message["role"] == "system" for message in messages):
        messages.insert(0, {"role": "system", "content": bundle.system})
    return messages


def _cached_input_tokens(usage: dict[str, Any]) -> int:
    if usage.get("cached_input_tokens") is not None:
        return int(usage["cached_input_tokens"] or 0)
    prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    value = prompt_details.get("cached_tokens", prompt_details.get("cache_read_input_tokens", 0))
    return int(value or 0)


def _log_prefix_saving(cached_tokens: int, model_ref: str) -> None:
    if not cached_tokens:
        return
    pricing = load_pricing(ROOT / "config" / "pricing.yaml", enforce=False)
    models = pricing.get("models", {})
    model = models.get(model_ref, {}) if isinstance(models, dict) else {}
    full_rate = model.get("input_per_1m_tokens_usd") if isinstance(model, dict) else None
    cached_rate = model.get("cached_input_per_1m_tokens_usd") if isinstance(model, dict) else None
    fx = pricing.get("usd_to_inr")
    if isinstance(full_rate, (int, float)) and isinstance(cached_rate, (int, float)) and isinstance(fx, (int, float)):
        saved_usd = cached_tokens * (float(full_rate) - float(cached_rate)) / 1_000_000
        from ParchiAi.types import fmt_money

        saving = fmt_money(saved_usd * float(fx), saved_usd)
    else:
        saving = "TBD (cached-input list rate is not configured)"
    logger.info(
        "Prefix-cache saving: %s cached input tokens; estimated list-price saving %s",
        cached_tokens,
        saving,
    )


def generate(bundle: PromptBundle, model_ref: str, ledger) -> GenResult:
    if not isinstance(bundle, PromptBundle):
        raise TypeError("generate expects a PromptBundle")
    messages = _messages(bundle)
    max_output_tokens = int(bundle.meta.get("max_output_tokens", 400))
    start = time.perf_counter()
    active_llm = _configured_llm
    if active_llm is None and os.getenv("STAGES", "real").casefold() == "fake":
        active_llm = FakeLLM()

    if isinstance(active_llm, FakeLLM) and not active_llm.answers:
        prompt_key = "\n".join(str(message.get("content", "")) for message in messages)
        active_llm.answers[prompt_key] = _fake_extractive_answer(bundle)

    parameters: dict[str, Any] = {}
    if os.getenv("OPENAI_PROMPT_CACHE") == "1":
        # Stable system prefix plus a repeatable key enables providers that
        # implement OpenAI's optional prompt-cache-key extension.
        prefix = next((item["content"] for item in messages if item["role"] == "system"), "")
        parameters["prompt_cache_key"] = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:64]
    if active_llm is None:
        response = chat(
            messages,
            model=model_ref,
            temperature=0.0,
            max_tokens=max_output_tokens,
            **parameters,
        )
    else:
        response = active_llm.chat(
            messages,
            model=model_ref,
            temperature=0.0,
            max_tokens=max_output_tokens,
            **parameters,
        )
    latency_ms = (time.perf_counter() - start) * 1000

    content = str(response.content)
    usage = dict(response.usage or {})
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
    token_source = str(getattr(response, "token_source", "provider"))
    if input_tokens is None:
        input_tokens = _estimate_tokens(messages)
        token_source = "estimated"
    if output_tokens is None:
        output_tokens = _estimate_tokens([{"content": content}])
        token_source = "estimated"
    input_tokens = int(input_tokens)
    output_tokens = int(output_tokens)

    if ledger is not None:
        ledger.record(
            "generate",
            model=model_ref,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            units=input_tokens + output_tokens,
            unit_name="tokens",
            latency_ms=latency_ms,
            escalated=bool(bundle.meta.get("route_escalated")),
            token_source=token_source,
            meta={
                "provider_model": getattr(response, "model", model_ref),
                "prefix_cache_tokens": _cached_input_tokens(usage),
                "max_output_tokens": max_output_tokens,
                "replayed": bool(getattr(response, "replayed", False)),
            },
        )
    _log_prefix_saving(_cached_input_tokens(usage), model_ref)
    return GenResult(
        answer=content,
        usage=usage,
        model=str(getattr(response, "model", model_ref)),
        token_source=token_source,
        replayed=bool(getattr(response, "replayed", False)),
    )
