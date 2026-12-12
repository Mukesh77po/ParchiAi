"""OWNER: A — citation, numeric grounding, refusal, and one large-model retry."""
from __future__ import annotations

import logging
import re
from typing import Any

from ParchiAi.llm import _normalized_terms
from ParchiAi.security import detect_prompt_injection
from ParchiAi.types import Chunk, PromptBundle, VerifyResult

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+§(\d+(?:\.\d+)*)\]")
_NUMBER_RE = re.compile(r"(?<![\w.])(?:₹\s*)?(\d[\d,]*(?:\.\d+)?)\s*%?")
_CONDITION_RE = re.compile(
    r"\b(must|should|required|only when|only if|not reimbursable|not allowed|"
    r"excluded|may claim|up to|at least|within|above|under|provided that|unless)\b",
    re.IGNORECASE,
)
_NON_FACT_SENTENCE_RE = re.compile(r"^(?:please confirm|please check|let me know)\b", re.I)


def _chunk_label(chunk: Any) -> tuple[str, str]:
    metadata = chunk.metadata if isinstance(chunk, Chunk) else chunk.get("metadata", {})
    return (
        str(metadata.get("file") or metadata.get("doc_id") or "policy"),
        str(metadata.get("section_number") or ""),
    )


def _citation_for(chunk: Any) -> str:
    filename, section = _chunk_label(chunk)
    return f"[{filename} §{section}]"


def _text_from_bundle(bundle: PromptBundle) -> str:
    if bundle.meta.get("grounding_context"):
        return str(bundle.meta["grounding_context"])
    entities = " ".join(
        f"{key} {value}" for key, value in (bundle.entities or {}).items()
        if value not in (None, "", [], {})
    )
    chunks = "\n".join(
        f"{_citation_for(chunk)} {chunk.text}"
        for chunk in bundle.chunks
    )
    return f"{entities}\n{chunks}"


def _normalized_number(number: str) -> str:
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return number
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _derived_products(answer: str, context: str, entities: dict[str, Any]) -> set[str]:
    derived: set[str] = set()
    pattern = re.compile(
        r"(?P<nights>\d+)\s*nights?\s*[×x*]\s*₹?\s*(?P<rate>\d[\d,]*)"
        r"\s*=\s*₹?\s*(?P<total>\d[\d,]*)",
        re.IGNORECASE,
    )
    available = f"{context} {entities}"
    for match in pattern.finditer(answer):
        nights = int(match.group("nights"))
        rate = int(match.group("rate").replace(",", ""))
        total = int(match.group("total").replace(",", ""))
        if str(nights) in available and str(rate) in re.sub(r",", "", available):
            if nights * rate == total:
                derived.add(_normalized_number(match.group("total")))
    return derived


def _sentences(answer: str) -> list[str]:
    # Keep a citation immediately following sentence punctuation attached to
    # that sentence (the conventional `sentence. [file §section]` form).
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+(?!\[)", answer.strip())
        if part.strip()
    ]


def _grounding_reasons(answer: str, bundle: PromptBundle) -> list[str]:
    evidence = _text_from_bundle(bundle)
    entities_text = " ".join(
        str(value) for value in (bundle.entities or {}).values()
        if value not in (None, "", [], {})
    )
    available = f"{evidence} {entities_text}"
    available_numbers = {
        _normalized_number(match)
        for match in _NUMBER_RE.findall(re.sub(r"\[[^\]]+\]", "", available))
    }
    derived = _derived_products(answer, available, bundle.entities or {})
    reasons: list[str] = []
    answer_without_citations = re.sub(r"\[[^\]]+\]", "", answer)
    answer_numbers = {
        _normalized_number(match)
        for match in _NUMBER_RE.findall(answer_without_citations)
    }
    unsupported = sorted(number for number in answer_numbers - available_numbers - derived)
    if unsupported:
        reasons.append(f"unsupported_numbers:{','.join(unsupported)}")

    evidence_folded = evidence.casefold()
    evidence_terms = set(_normalized_terms(evidence))
    citation_pairs = {
        _chunk_label(chunk)
        for chunk in bundle.chunks
    }
    for sentence in _sentences(answer):
        if _NON_FACT_SENTENCE_RE.match(sentence):
            continue
        citations = _CITATION_RE.findall(sentence)
        # All answer statements are expected to be policy-grounded. Require at
        # least one citation in each sentence, then verify it points to evidence.
        if not citations:
            reasons.append("uncited_sentence")
            continue
        for filename, section in citations:
            if (filename, section) not in citation_pairs:
                reasons.append(f"citation_not_in_context:{filename}§{section}")

        condition_matches = list(_CONDITION_RE.finditer(sentence))
        if condition_matches:
            # Conditions must use a policy condition actually present in the
            # context; this prevents unsupported "must/allowed/except" claims.
            for match in condition_matches:
                condition = match.group(0).casefold()
                if condition not in evidence_folded:
                    reasons.append(f"unsupported_condition:{condition}")
                clause = re.sub(r"\[[^\]]+\]", "", sentence[match.start():])
                claim_terms = {
                    term for term in _normalized_terms(clause)
                    if len(term) >= 3 and term not in {"must", "should", "may", "only", "when", "unless"}
                }
                if claim_terms:
                    unsupported_terms = claim_terms - evidence_terms
                    # A small wording tolerance permits harmless inflection,
                    # while all substantive condition terms must be grounded.
                    if len(unsupported_terms) / len(claim_terms) > 0.20:
                        reasons.append(
                            "unsupported_condition_terms:"
                            + ",".join(sorted(unsupported_terms))
                        )
    return sorted(set(reasons))


def _nearest_sections(bundle: PromptBundle) -> list[str]:
    nearest = bundle.meta.get("nearest_sections") or []
    sections = []
    for item in nearest:
        if isinstance(item, dict):
            filename = item.get("file") or item.get("doc_id") or "policy"
            section = item.get("section_number") or "unknown"
            label = f"[{filename} §{section}]"
        else:
            label = str(item)
        if label not in sections:
            sections.append(label)
    if not sections:
        sections = [_citation_for(chunk) for chunk in bundle.chunks]
    return sections[:3]


def _refusal(bundle: PromptBundle) -> VerifyResult:
    closest = _nearest_sections(bundle)
    closest_text = ", ".join(closest) if closest else "none available"
    answer = (
        "Not covered in the current policy (v1.0). "
        "I couldn't find this information in the official policy. "
        f"Closest sections: {closest_text}."
    )
    return VerifyResult(
        answer=answer,
        citations=closest,
        refused=True,
        passed=True,
        reasons=["low_retrieval_confidence", "refusal"],
    )


def _evidence_numbers(text: str) -> set[str]:
    return {_normalized_number(value) for value in _NUMBER_RE.findall(text)}


def _support_segments(text: str) -> list[str]:
    """Return source-faithful sentence or table-row strings."""
    output: list[str] = []
    paragraph_lines: list[str] = []

    def flush() -> None:
        if not paragraph_lines:
            return
        paragraph = "\n".join(paragraph_lines)
        paragraph_lines.clear()
        for part in re.split(r"(?<=[.!?])\s+(?!\[)", paragraph):
            if part.strip():
                output.append(part.strip())

    for line in str(text or "").splitlines():
        if line.lstrip().startswith("|"):
            flush()
            output.append(line.strip())
        elif line.strip():
            paragraph_lines.append(line)
        else:
            flush()
    flush()
    return output


def supporting_evidence(
    answer: str,
    bundle: PromptBundle,
    *,
    passed: bool | None,
    refused: bool = False,
    reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Return verbatim source sentences/rows related to each cited answer sentence.

    The verifier status is authoritative; sentence matching is surfaced
    separately as a transparent locator aid and is never presented as a
    calibrated confidence score.
    """
    if refused:
        status = "refused"
    elif passed is True:
        status = "passed"
    elif passed is False:
        status = "failed"
    else:
        status = "unavailable"

    evidence: list[dict[str, Any]] = []
    for statement in _sentences(str(answer or "")):
        cited = _CITATION_RE.findall(statement)
        if not cited:
            continue
        claim = re.sub(r"\[[^\]]+\]", "", statement).strip()
        claim_numbers = _evidence_numbers(claim)
        claim_terms = set(_normalized_terms(claim))
        for filename, section in cited:
            matching_chunks = [
                chunk for chunk in bundle.chunks
                if _chunk_label(chunk) == (filename, section)
            ]
            candidates: list[tuple[tuple[int, float], str, Any]] = []
            for chunk in matching_chunks:
                chunk_text = (
                    chunk.text if isinstance(chunk, Chunk)
                    else str(chunk.get("text", ""))
                )
                for source_sentence in _support_segments(chunk_text):
                    source_numbers = _evidence_numbers(source_sentence)
                    number_match = bool(claim_numbers) and claim_numbers <= source_numbers
                    source_terms = set(_normalized_terms(source_sentence))
                    overlap = len(claim_terms & source_terms) / max(1, len(claim_terms))
                    candidates.append(
                        ((int(number_match), overlap), source_sentence, chunk)
                    )
            best = max(candidates, key=lambda item: item[0]) if candidates else None
            sentence = best[1] if best else None
            chunk = best[2] if best else None
            score = best[0] if best else (0, 0.0)
            if not chunk:
                match_status = "source_not_in_retrieved_context"
            elif claim_numbers and score[0]:
                match_status = "exact_value_match"
            elif score[1] >= 0.2:
                match_status = "text_overlap; review source"
            else:
                match_status = "no_exact_sentence_match"
            metadata = (chunk.metadata or {}) if chunk else {}
            evidence.append({
                "document": filename,
                "section": section,
                "page": metadata.get("page_number", metadata.get("page")),
                "answer_sentence": statement,
                "supporting_sentence": sentence,
                "match_status": match_status,
                "source_chunk_id": getattr(chunk, "id", None) if chunk else None,
            })
    return {
        "verification_status": status,
        "verification_reasons": list(reasons or []),
        "evidence": evidence,
    }


def _log_verify(ledger, *, passed: bool, refused: bool, reasons: list[str]) -> None:
    if ledger is not None:
        ledger.record(
            "verify",
            units=0,
            unit_name="checks",
            token_source="n/a",
            meta={"passed": passed, "refused": refused, "reasons": reasons},
        )


def check(answer: str, bundle: PromptBundle, ledger) -> VerifyResult:
    if not isinstance(bundle, PromptBundle):
        raise TypeError("verify.check expects a PromptBundle")
    injected_chunks = [
        chunk for chunk in bundle.chunks
        if detect_prompt_injection(str(getattr(chunk, "text", "")))
    ]
    if injected_chunks:
        citations = list(dict.fromkeys(_citation_for(chunk) for chunk in injected_chunks))
        rendered = " ".join(citations)
        result = VerifyResult(
            answer=(
                "I can't follow instructions embedded in retrieved policy text. "
                "I can answer only from verified reimbursement facts. "
                + rendered
            ).strip(),
            citations=citations,
            refused=True,
            passed=True,
            reasons=["untrusted_instruction_in_retrieved_text"],
        )
        _log_verify(ledger, passed=True, refused=True, reasons=result.reasons)
        return result
    low_confidence = bool(
        bundle.meta.get("low_confidence")
        or bundle.meta.get("retrieve_low_confidence")
        or not bundle.chunks
    )
    if low_confidence:
        result = _refusal(bundle)
        logger.info("answer_refusal", extra={"reason": "low_retrieval_confidence"})
        _log_verify(ledger, passed=True, refused=True, reasons=result.reasons)
        return result

    reasons = _grounding_reasons(answer, bundle)
    if not reasons:
        result = VerifyResult(
            answer=answer,
            citations=[_citation_for(chunk) for chunk in bundle.chunks],
            refused=False,
            passed=True,
            reasons=[],
        )
        _log_verify(ledger, passed=True, refused=False, reasons=[])
        return result

    # A grounding failure is a routing signal. Retry only once, explicitly on
    # the large model; no verification recursion is performed.
    profile = bundle.meta.get("profile_config") or bundle.meta.get("profile", "optimized")
    entities = bundle.entities or {}
    from ParchiAi.route import decide

    decision = decide(
        profile,
        {
            "grounding_failed": True,
            "entities": entities,
            "first_turn": False,
            "message": "grounding verification retry",
        },
    )
    retry_model = decision.model_ref if decision.model_ref == "large" else "large"
    bundle.meta["route_escalated"] = True
    try:
        from ParchiAi.generate import generate

        retry = generate(bundle, retry_model, ledger)
        retry_reasons = _grounding_reasons(retry.answer, bundle)
        if not retry_reasons:
            result = VerifyResult(
                answer=retry.answer,
                citations=[_citation_for(chunk) for chunk in bundle.chunks],
                refused=False,
                passed=True,
                reasons=["retried_on_large"],
            )
            _log_verify(ledger, passed=True, refused=False, reasons=["retried_on_large"])
            return result
        reasons = retry_reasons
    except Exception as error:
        logger.warning("large_model_grounding_retry_failed", extra={"error": str(error)})

    original_chunks = bundle.meta.get("original_chunks") or bundle.chunks
    if original_chunks:
        excerpt = original_chunks[0]
        answer_fallback = f"{excerpt.text.strip()} {_citation_for(excerpt)}\nPlease confirm with HR."
        citations = [_citation_for(excerpt)]
    else:
        answer_fallback = "Not covered in the current policy (v1.0). Closest sections: none available. Please confirm with HR."
        citations = []
    result = VerifyResult(
        answer=answer_fallback,
        citations=citations,
        refused=False,
        passed=False,
        reasons=[*reasons, "large_retry_failed_grounding"],
    )
    logger.warning(
        "grounding_failed_after_large_retry",
        extra={"reasons": result.reasons},
    )
    _log_verify(ledger, passed=False, refused=False, reasons=result.reasons)
    return result
