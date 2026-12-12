"""Frozen shared data contracts for ParchiAi."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

STAGES = (
    "embed_query", "cache_lookup", "rewrite", "retrieve", "rerank",
    "context_compress", "generate", "verify", "infra_alloc", "ingestion_alloc",
)


@dataclass
class StageCost:
    stage: str
    model: str | None
    input_tokens: int
    output_tokens: int
    units: float
    unit_name: str
    cost_usd: float
    cost_inr: float
    latency_ms: float
    token_source: Literal["provider", "estimated", "n/a"]
    cache_hit: bool = False
    escalated: bool = False
    meta: dict = field(default_factory=dict)


@dataclass
class TurnResult:
    answer: str
    citations: list[str]
    entities: dict
    stage_costs: list[StageCost]
    total_cost_inr: float
    total_cost_usd: float
    cache_hit: bool
    escalated: bool
    escalation_reasons: list[str]
    refused: bool
    clarification_requested: bool
    latency_ms: float
    profile: str
    replayed: bool = False
    trace: dict[str, Any] = field(default_factory=dict)
    route: str = "llm"


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any]
    score: float | None = None
    id: str | None = None


@dataclass
class PromptBundle:
    system: str = ""
    messages: list[dict[str, str]] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteDecision:
    model_ref: str
    escalated: bool = False
    reasons: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenResult:
    answer: str
    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    token_source: Literal["provider", "estimated", "n/a"] = "n/a"
    replayed: bool = False


@dataclass
class VerifyResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    passed: bool = True
    reasons: list[str] = field(default_factory=list)


@dataclass
class CacheHit:
    answer: str
    similarity: float
    citations: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnLedger:
    session_id: str
    turn_id: str
    turn_index: int
    profile: str
    policy_version: str
    shadow: bool = False
    costs: list[StageCost] = field(default_factory=list)


def fmt_money(inr: float, usd: float | None = None) -> str:
    if usd is None:
        return f"₹{inr:,.2f}"
    return f"₹{inr:,.2f} (${usd:,.4f})"
