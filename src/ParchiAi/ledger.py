"""OWNER: A — SQLite stage-cost ledger using published pricing configuration."""
from __future__ import annotations

import csv
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ParchiAi.config import ROOT, load_pricing
from ParchiAi.types import STAGES, StageCost, fmt_money

LEDGER_COLUMNS = (
    "id", "session_id", "turn_id", "turn_index", "stage", "model",
    "input_tokens", "output_tokens", "units", "unit_name", "unit_price_usd",
    "cost_usd", "cost_inr", "latency_ms", "cache_hit", "escalated",
    "token_source", "shadow", "profile", "policy_version", "created_at", "route",
)
DEFAULT_DB_PATH = ROOT / "out" / "ledger.sqlite"
SUMMARY_STAGE = "turn_summary"


class PricingUnavailableError(ValueError):
    """A missing list price prevents honest cost calculation."""


class TurnLedger:
    """Collect per-stage costs and persist one summary row per completed turn."""

    def __init__(
        self,
        session_id: str,
        turn_id: str | None = None,
        turn_index: int = 1,
        profile: str = "optimized",
        policy_version: str = "v1.0",
        *,
        shadow: bool = False,
        db_path: str | Path = DEFAULT_DB_PATH,
        pricing: dict[str, Any] | None = None,
        pricing_path: str | Path | None = None,
    ):
        self.session_id = session_id
        self.turn_id = turn_id or str(uuid.uuid4())
        self.turn_index = int(turn_index)
        self.profile = profile
        self.policy_version = policy_version
        self.shadow = bool(shadow)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.pricing = pricing if pricing is not None else load_pricing(
            pricing_path or ROOT / "config" / "pricing.yaml", enforce=False
        )
        self.costs: list[StageCost] = []
        self.last_signals: dict[str, Any] = {}
        self._create_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_schema(self) -> None:
        columns_sql = """
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            turn_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL,
            stage TEXT NOT NULL,
            model TEXT,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            units REAL NOT NULL,
            unit_name TEXT NOT NULL,
            unit_price_usd REAL NOT NULL,
            cost_usd REAL NOT NULL,
            cost_inr REAL NOT NULL,
            latency_ms REAL NOT NULL,
            cache_hit INTEGER NOT NULL,
            escalated INTEGER NOT NULL,
            token_source TEXT NOT NULL,
            shadow INTEGER NOT NULL,
            profile TEXT NOT NULL,
            policy_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            route TEXT NOT NULL DEFAULT 'llm'
        """
        with self._connect() as connection:
            connection.execute(f"CREATE TABLE IF NOT EXISTS ledger ({columns_sql})")
            existing_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(ledger)")
            }
            if "route" not in existing_columns:
                connection.execute(
                    "ALTER TABLE ledger ADD COLUMN route TEXT NOT NULL DEFAULT 'llm'"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_ledger_turn "
                "ON ledger(session_id, turn_id, shadow)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_ledger_one_summary "
                "ON ledger(session_id, turn_id, shadow) WHERE stage='turn_summary'"
            )

    def _usd_to_inr(self) -> float:
        rate = self.pricing.get("usd_to_inr")
        if not isinstance(rate, (int, float)) or rate <= 0:
            raise PricingUnavailableError("usd_to_inr is TBD or invalid; costs are not reportable")
        return float(rate)

    def _allow_unpriced_placeholder(self) -> bool:
        return bool(self.pricing.get("_placeholder_pricing") or self.pricing.get("_placeholder_paths"))

    def _resolve_model(self, model: str | None) -> tuple[str | None, dict[str, Any]]:
        if model is None:
            return None, {}
        models = self.pricing.get("models", {})
        ref = model
        visited: set[str] = set()
        while ref in models and isinstance(models[ref], dict) and "ref" in models[ref]:
            if ref in visited:
                raise PricingUnavailableError(f"Cyclic model reference in pricing: {model}")
            visited.add(ref)
            ref = str(models[ref]["ref"])
        details = models.get(ref, {})
        if not isinstance(details, dict):
            details = {}
        return ref, details

    def _cost(
        self,
        *,
        stage: str,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        units: float,
        unit_name: str,
        unit_price_usd: float | None,
        cached_input_tokens: int = 0,
    ) -> tuple[float, float]:
        if unit_price_usd is not None:
            price = float(unit_price_usd)
            return units * price, price

        if unit_name in {"query/1k", "queries/1k"}:
            section = self.pricing.get("embeddings" if stage == "embed_query" else "reranker", {})
            configured = section.get("local_compute_usd_per_1k_queries")
            if not isinstance(configured, (int, float)):
                if self._allow_unpriced_placeholder():
                    return 0.0, 0.0
                raise PricingUnavailableError(f"{stage} local-compute price is TBD")
            price = float(configured)
            return units * price / 1000.0, price / 1000.0

        if stage == "infra_alloc":
            configured = self.pricing.get("infra", {}).get("host_hourly_usd")
            throughput = self.pricing.get("infra", {}).get("measured_queries_per_hour")
            if not isinstance(configured, (int, float)) or not isinstance(throughput, (int, float)) or throughput <= 0:
                if self._allow_unpriced_placeholder():
                    return 0.0, 0.0
                raise PricingUnavailableError("Infrastructure allocation pricing or throughput is TBD")
            price = float(configured) / float(throughput)
            return units * price, price
        if stage == "ingestion_alloc":
            configured = self.pricing.get("infra", {}).get("ingestion_usd_total")
            lifetime = self.pricing.get("infra", {}).get("assumed_corpus_queries_lifetime")
            if not isinstance(configured, (int, float)) or not isinstance(lifetime, (int, float)) or lifetime <= 0:
                if self._allow_unpriced_placeholder():
                    return 0.0, 0.0
                raise PricingUnavailableError("Ingestion allocation pricing or lifetime is TBD")
            price = float(configured) / float(lifetime)
            return units * price, price

        model_key, model_pricing = self._resolve_model(model)
        if not model_pricing:
            if input_tokens == 0 and output_tokens == 0 and units == 0:
                return 0.0, 0.0
            if self._allow_unpriced_placeholder():
                return 0.0, 0.0
            raise PricingUnavailableError(f"No model pricing configured for {model!r}")
        input_rate = model_pricing.get("input_per_1m_tokens_usd")
        output_rate = model_pricing.get("output_per_1m_tokens_usd")
        if not isinstance(input_rate, (int, float)) or not isinstance(output_rate, (int, float)):
            if self._allow_unpriced_placeholder():
                return 0.0, 0.0
            raise PricingUnavailableError(f"Token prices for model {model_key!r} are TBD")
        cached_input_tokens = int(cached_input_tokens or 0)
        if cached_input_tokens < 0 or cached_input_tokens > input_tokens:
            raise ValueError("cached_input_tokens must be between zero and input_tokens")
        cached_rate = model_pricing.get("cached_input_per_1m_tokens_usd")
        if cached_input_tokens and not isinstance(cached_rate, (int, float)):
            if self._allow_unpriced_placeholder():
                return 0.0, 0.0
            raise PricingUnavailableError(
                f"Cached-input token price for model {model_key!r} is TBD"
            )
        billed_input = (
            (input_tokens - cached_input_tokens) * float(input_rate)
            + cached_input_tokens * float(cached_rate or input_rate)
        )
        total = (billed_input + output_tokens * float(output_rate)) / 1_000_000
        token_units = input_tokens + output_tokens
        effective_price = total / token_units if token_units else 0.0
        return total, effective_price

    def record(
        self,
        stage: str,
        model: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        units: float = 0,
        unit_name: str = "tokens",
        latency_ms: float = 0,
        cache_hit: bool = False,
        escalated: bool = False,
        token_source: Literal["provider", "estimated", "n/a"] = "n/a",
        *,
        unit_price_usd: float | None = None,
        cost_usd: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> StageCost:
        if stage not in STAGES:
            raise ValueError(f"Unknown ledger stage {stage!r}; expected one of {STAGES}")
        if min(input_tokens, output_tokens) < 0 or units < 0:
            raise ValueError("Token and unit counts must be non-negative")
        if unit_name == "tokens" and units == 0:
            units = input_tokens + output_tokens
        if token_source not in {"provider", "estimated", "n/a"}:
            raise ValueError(f"Invalid token_source {token_source!r}")
        if cost_usd is None:
            calculated_cost, effective_price = self._cost(
                stage=stage,
                model=model,
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                units=float(units),
                unit_name=unit_name,
                unit_price_usd=unit_price_usd,
                cached_input_tokens=int((meta or {}).get(
                    "prefix_cache_tokens", (meta or {}).get("cached_input_tokens", 0)
                ) or 0),
            )
        else:
            # Explicit costs are reserved for ingestion/import paths that already
            # derived the charge from the configured published unit rate.
            calculated_cost = float(cost_usd)
            effective_price = float(unit_price_usd or 0.0)
        try:
            inr = calculated_cost * self._usd_to_inr()
        except PricingUnavailableError:
            if not self._allow_unpriced_placeholder():
                raise
            inr = 0.0
            (meta := dict(meta or {}))["pricing_placeholder"] = True
        cost = StageCost(
            stage=stage,
            model=model,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            units=float(units),
            unit_name=unit_name,
            cost_usd=calculated_cost,
            cost_inr=inr,
            latency_ms=float(latency_ms),
            token_source=token_source,
            cache_hit=bool(cache_hit),
            escalated=bool(escalated),
            meta=meta or {},
        )
        self.costs.append(cost)
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO ledger ({', '.join(LEDGER_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in LEDGER_COLUMNS)})",
                (
                    str(uuid.uuid4()), self.session_id, self.turn_id, self.turn_index,
                    stage, model, int(input_tokens), int(output_tokens), float(units),
                    unit_name, effective_price, calculated_cost, inr, float(latency_ms),
                    int(bool(cache_hit)), int(bool(escalated)), token_source,
                    int(self.shadow), self.profile, self.policy_version,
                    datetime.now(timezone.utc).isoformat(),
                    str((meta or {}).get("route", "llm")),
                ),
            )
        return cost

    def infra_alloc(self, *, latency_ms: float = 0) -> StageCost:
        return self.record(
            "infra_alloc", units=1, unit_name="turn", latency_ms=latency_ms,
            token_source="n/a",
        )

    def ingestion_alloc(self, *, latency_ms: float = 0) -> StageCost:
        return self.record(
            "ingestion_alloc", units=1, unit_name="turn", latency_ms=latency_ms,
            token_source="n/a",
        )

    def finalize(self, *, latency_ms: float | None = None, route: str = "llm") -> StageCost:
        """Persist the required per-turn summary row; summary is not double-counted."""
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT input_tokens, output_tokens, units, cost_usd, cost_inr, latency_ms, route "
                "FROM ledger WHERE session_id=? AND turn_id=? AND shadow=? AND stage=?",
                (self.session_id, self.turn_id, int(self.shadow), SUMMARY_STAGE),
            ).fetchone()
        if existing:
            return StageCost(
                stage=SUMMARY_STAGE, model=None,
                input_tokens=int(existing["input_tokens"]),
                output_tokens=int(existing["output_tokens"]),
                units=float(existing["units"]), unit_name="stages",
                cost_usd=float(existing["cost_usd"]), cost_inr=float(existing["cost_inr"]),
                latency_ms=float(existing["latency_ms"]), token_source="n/a",
                meta={"route": str(existing["route"] or "llm")},
            )
        total_usd = sum(item.cost_usd for item in self.costs)
        try:
            total_inr = total_usd * self._usd_to_inr()
        except PricingUnavailableError:
            if not self._allow_unpriced_placeholder():
                raise
            total_inr = 0.0
        elapsed = float(latency_ms) if latency_ms is not None else sum(
            item.latency_ms for item in self.costs
        )
        summary = StageCost(
            stage=SUMMARY_STAGE,
            model=None,
            input_tokens=sum(item.input_tokens for item in self.costs),
            output_tokens=sum(item.output_tokens for item in self.costs),
            units=float(len(self.costs)),
            unit_name="stages",
            cost_usd=total_usd,
            cost_inr=total_inr,
            latency_ms=elapsed,
            token_source="n/a",
            meta={"route": str(route)},
        )
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO ledger ({', '.join(LEDGER_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in LEDGER_COLUMNS)})",
                (
                    str(uuid.uuid4()), self.session_id, self.turn_id, self.turn_index,
                    SUMMARY_STAGE, None, summary.input_tokens, summary.output_tokens,
                    summary.units, summary.unit_name, 0.0, total_usd, total_inr,
                    elapsed, 0, int(any(item.escalated for item in self.costs)),
                    "n/a", int(self.shadow), self.profile, self.policy_version,
                    datetime.now(timezone.utc).isoformat(),
                    str(route),
                ),
            )
        return summary

    def totals(self) -> dict[str, float]:
        """Return this turn's product totals, omitting shadow rows and summary duplicate."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(SUM(cost_usd),0), COALESCE(SUM(cost_inr),0) "
                "FROM ledger WHERE session_id=? AND turn_id=? AND shadow=0 AND stage<>?",
                (self.session_id, self.turn_id, SUMMARY_STAGE),
            ).fetchone()
        return {"cost_usd": float(row[0]), "cost_inr": float(row[1])}

    def assert_reportable(self) -> None:
        if self.pricing.get("_placeholder_pricing") or self.pricing.get("_placeholder_paths"):
            from ParchiAi.config import PLACEHOLDER_NOTICE

            raise PricingUnavailableError(PLACEHOLDER_NOTICE)

    def export_csv(self, path: str | Path) -> Path:
        self.assert_reportable()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection, destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(LEDGER_COLUMNS)
            cursor = connection.execute(
                f"SELECT {', '.join(LEDGER_COLUMNS)} FROM ledger "
                "WHERE session_id=? AND turn_id=? ORDER BY created_at, id",
                (self.session_id, self.turn_id),
            )
            writer.writerows(cursor.fetchall())
        return destination


def fmt_ledger_cost(inr: float, usd: float) -> str:
    """Shared display helper for ledger CLIs."""
    return fmt_money(inr, usd)
