"""OWNER: B — local FastAPI surface for chat, shadow comparison, and evidence."""
from __future__ import annotations

import os
import logging
import sqlite3
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ParchiAi import cache, memory
from ParchiAi.config import PLACEHOLDER_NOTICE, ROOT, load_pricing
from ParchiAi.ledger import DEFAULT_DB_PATH, SUMMARY_STAGE
from ParchiAi.pii import RateLimitExceededError
from ParchiAi.pipeline import run_turn
from ParchiAi.types import fmt_money

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=1000)
    employee_id: str = "demo-employee"
    grade: str = "L3"
    home_city: str = "Bengaluru"
    profile: str | None = None
    policy_version: str = "v1.0"


class ShadowRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=1000)
    profile: str | None = None
    shadow_profile: str | None = None


def _pricing_path() -> Path:
    return Path(os.getenv("PARCHIAI_PRICING_PATH", ROOT / "config" / "pricing.yaml"))


def _placeholder_fields(pricing: dict[str, Any] | None) -> dict[str, Any]:
    placeholder = bool(
        pricing is None
        or pricing.get("_placeholder_pricing")
        or pricing.get("_placeholder_paths")
        or pricing.get("test_only")
    )
    return {
        "placeholder_pricing": placeholder,
        "pricing_notice": PLACEHOLDER_NOTICE if placeholder else "",
    }


def _serialize_turn(result, pricing: dict[str, Any] | None) -> dict[str, Any]:
    payload = asdict(result)
    payload.update(_placeholder_fields(pricing))
    payload["total_cost_display"] = fmt_money(result.total_cost_inr, result.total_cost_usd)
    for cost in payload["stage_costs"]:
        cost["cost_display"] = fmt_money(cost["cost_inr"], cost["cost_usd"])
    return payload


def _session_db_path() -> Path:
    return Path(os.getenv("PARCHIAI_SESSION_DB", memory.DB_PATH))


def _ledger_db_path() -> Path:
    return Path(os.getenv("PARCHIAI_LEDGER_DB", DEFAULT_DB_PATH))


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.pricing = None
        application.state.pricing = load_pricing(_pricing_path(), enforce=True)
        cache.configure_cache(
            os.getenv("PARCHIAI_CACHE_BACKEND", "auto"),
            db_path=os.getenv("PARCHIAI_CACHE_DB", cache.DEFAULT_DB_PATH),
        )
        application.state.warmup = {}
        if os.getenv("STAGES", "real").casefold() == "real":
            from ParchiAi import llm, rerank

            for name, warm in (
                ("embedding", llm.warm_embedding_model),
                ("reranker", rerank.warm_reranker),
            ):
                try:
                    application.state.warmup[name] = warm()
                except Exception as exc:
                    logger.warning(
                        "startup model warmup failed",
                        extra={"component": name, "error": type(exc).__name__},
                    )
                    application.state.warmup[name] = {
                        "loaded": False,
                        "error": type(exc).__name__,
                    }
        yield

    app = FastAPI(title="ParchiAi", version="1.0", lifespan=lifespan)
    app.state.pricing = None

    @app.post("/chat")
    def chat(request: ChatRequest):
        session_id = request.session_id or str(uuid.uuid4())
        existing = memory.load_session(session_id, _session_db_path())
        if existing is None:
            memory.create_session(
                session_id=session_id,
                employee_id=request.employee_id,
                grade=request.grade,
                home_city=request.home_city,
                policy_version=request.policy_version,
                db_path=_session_db_path(),
            )
        try:
            result = run_turn(
                session_id,
                request.message,
                request.profile or os.getenv("PROFILE", "optimized"),
                shadow=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except Exception as exc:
            # The API remains available on a bad stage/provider call; the
            # pipeline normally converts these into grounded refusals.
            raise HTTPException(
                status_code=503, detail=f"Turn could not be completed: {type(exc).__name__}"
            ) from exc
        response = _serialize_turn(result, app.state.pricing)
        response["session_id"] = session_id
        return response

    @app.post("/shadow")
    def shadow(request: ShadowRequest):
        if memory.load_session(
            request.session_id, _session_db_path(), touch=False
        ) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        current_profile = request.profile or os.getenv("PROFILE", "optimized")
        other_profile = request.shadow_profile or (
            "baseline" if current_profile != "baseline" else "optimized"
        )
        if other_profile == current_profile:
            raise HTTPException(status_code=400, detail="Shadow profile must differ from current profile")
        try:
            result = run_turn(
                request.session_id,
                request.message,
                other_profile,
                shadow=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503, detail=f"Shadow turn failed: {type(exc).__name__}"
            ) from exc
        response = _serialize_turn(result, app.state.pricing)
        response["shadow"] = True
        response["session_id"] = request.session_id
        return response

    @app.get("/session/{session_id}")
    def get_session(session_id: str):
        session = memory.load_session(session_id, _session_db_path())
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        session["recent_turns"] = memory.recent_turns(
            session_id, limit=20, db_path=_session_db_path()
        )
        return session

    @app.get("/v1/models")
    def configured_models():
        """Expose configured model IDs for local OpenAI-compatible discovery clients."""
        provider = os.getenv("PARCHIAI_PROVIDER", "groq").casefold()
        if provider == "groq":
            candidates = (
                os.getenv("GROQ_MODEL", ""),
                os.getenv("GROQ_SMALL_MODEL", ""),
                os.getenv("GROQ_LARGE_MODEL", ""),
                os.getenv("GROQ_FRONTIER_MODEL", ""),
            )
        else:
            models = (app.state.pricing or {}).get("models", {})
            candidates = tuple(
                value.get("model", "")
                for value in models.values()
                if isinstance(value, dict) and value.get("provider") == provider
            )
        ids = list(dict.fromkeys(
            str(model).strip()
            for model in candidates
            if str(model).strip() and str(model).strip().upper() != "TBD"
        ))
        return {
            "object": "list",
            "data": [
                {"id": model, "object": "model", "created": 0, "owned_by": provider}
                for model in ids
            ],
        }

    @app.get("/ledger/summary")
    def ledger_summary():
        database = _ledger_db_path()
        if not database.exists():
            return {
                **_placeholder_fields(app.state.pricing),
                "total_cost_display": fmt_money(0.0, 0.0),
                "stages": [],
            }
        try:
            with sqlite3.connect(database) as connection:
                rows = connection.execute(
                    """SELECT stage, COUNT(*) AS row_count,
                              COALESCE(SUM(cost_inr), 0), COALESCE(SUM(cost_usd), 0)
                       FROM ledger
                       WHERE shadow = 0 AND stage <> ?
                       GROUP BY stage ORDER BY stage""",
                    (SUMMARY_STAGE,),
                ).fetchall()
                totals = connection.execute(
                    """SELECT COALESCE(SUM(cost_inr), 0), COALESCE(SUM(cost_usd), 0)
                       FROM ledger WHERE shadow = 0 AND stage <> ?""",
                    (SUMMARY_STAGE,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503, detail="Ledger database unavailable") from exc
        return {
            **_placeholder_fields(app.state.pricing),
            "total_cost_display": fmt_money(float(totals[0]), float(totals[1])),
            "stages": [
                {
                    "stage": row[0],
                    "rows": int(row[1]),
                    "cost_inr": float(row[2]),
                    "cost_usd": float(row[3]),
                    "cost_display": fmt_money(float(row[2]), float(row[3])),
                }
                for row in rows
            ],
        }

    @app.get("/ledger/usage")
    def ledger_usage():
        """Return recent turn-level model usage without transcript or session IDs."""
        database = _ledger_db_path()
        pricing_models = (app.state.pricing or {}).get("models", {})
        groq_model = (
            os.getenv("GROQ_MODEL")
            or os.getenv("GROQ_SMALL_MODEL")
            or os.getenv("GROQ_LARGE_MODEL")
            or (
                pricing_models.get("small", {}).get("model")
                if isinstance(pricing_models.get("small"), dict) else None
            )
        )
        if not groq_model or str(groq_model).upper() == "TBD":
            groq_model = None

        def configured_model_name(model_ref):
            """Resolve a ledger model key to its configured provider model ID."""
            original_ref = str(model_ref or "")
            alias = original_ref.casefold()
            if alias in {"small", "optimized", "haiku"}:
                env_names = ("GROQ_SMALL_MODEL", "GROQ_MODEL")
            elif alias in {"frontier", "baseline_frontier", "opus"}:
                env_names = ("GROQ_FRONTIER_MODEL", "GROQ_LARGE_MODEL", "GROQ_MODEL")
            else:
                env_names = ("GROQ_LARGE_MODEL", "GROQ_MODEL")
            configured = next(
                (os.getenv(name, "").strip() for name in env_names if os.getenv(name, "").strip()),
                "",
            )
            if configured:
                return configured
            ref = original_ref
            visited = set()
            while ref in pricing_models and ref not in visited:
                visited.add(ref)
                details = pricing_models.get(ref)
                if not isinstance(details, dict):
                    break
                if details.get("model") and str(details["model"]).upper() != "TBD":
                    return str(details["model"])
                next_ref = details.get("ref")
                if not next_ref:
                    break
                ref = str(next_ref)
            return ref or "Unknown model"

        def model_token_pricing_available(model_ref):
            ref = str(model_ref or "")
            visited = set()
            details = {}
            while ref in pricing_models and ref not in visited:
                visited.add(ref)
                details = pricing_models.get(ref)
                if not isinstance(details, dict):
                    return False
                next_ref = details.get("ref")
                if not next_ref:
                    break
                ref = str(next_ref)
            input_rate = details.get("input_per_1m_tokens_usd")
            output_rate = details.get("output_per_1m_tokens_usd")
            fx = (app.state.pricing or {}).get("usd_to_inr")
            return (
                isinstance(input_rate, (int, float))
                and isinstance(output_rate, (int, float))
                and isinstance(fx, (int, float))
                and float(fx) > 0
            )

        if not database.exists():
            return {
                "provider": os.getenv("PARCHIAI_PROVIDER", "groq"),
                "provider_label": "Groq",
                "model": groq_model,
                "pricing_reportable": not _placeholder_fields(app.state.pricing)[
                    "placeholder_pricing"
                ],
                "turns": [],
            }
        model_stages = ("rewrite", "generate", "verify", "context_compress")
        try:
            with sqlite3.connect(database) as connection:
                connection.row_factory = sqlite3.Row
                summaries = connection.execute(
                    """SELECT session_id, turn_id, turn_index, profile, route,
                              latency_ms, created_at
                       FROM ledger
                       WHERE shadow = 0 AND stage = ?
                       ORDER BY created_at DESC
                       LIMIT 100""",
                    (SUMMARY_STAGE,),
                ).fetchall()
                turns = []
                for summary in reversed(summaries):
                    stage_rows = connection.execute(
                        """SELECT stage, model, input_tokens, output_tokens, cost_inr,
                                  cost_usd, token_source
                           FROM ledger
                           WHERE shadow = 0 AND session_id = ? AND turn_id = ?
                              AND stage IN (?, ?, ?, ?)""",
                        (summary["session_id"], summary["turn_id"], *model_stages),
                    ).fetchall()
                    provider_rows = [
                        row for row in stage_rows
                        if row["token_source"] == "provider"
                        and (int(row["input_tokens"] or 0) + int(row["output_tokens"] or 0)) > 0
                    ]
                    if provider_rows:
                        groq_cost_inr = sum(float(row["cost_inr"] or 0) for row in provider_rows)
                        groq_cost_usd = sum(float(row["cost_usd"] or 0) for row in provider_rows)
                        input_tokens = sum(int(row["input_tokens"] or 0) for row in provider_rows)
                        output_tokens = sum(int(row["output_tokens"] or 0) for row in provider_rows)
                        model_groups = {}
                        for row in provider_rows:
                            model_name = configured_model_name(row["model"])
                            group = model_groups.setdefault(model_name, {
                                "model": model_name,
                                "calls": 0,
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "cost_inr": 0.0,
                                "cost_usd": 0.0,
                                "cost_reportable": True,
                            })
                            group["calls"] += 1
                            group["input_tokens"] += int(row["input_tokens"] or 0)
                            group["output_tokens"] += int(row["output_tokens"] or 0)
                            group["cost_inr"] += float(row["cost_inr"] or 0)
                            group["cost_usd"] += float(row["cost_usd"] or 0)
                            group["cost_reportable"] = (
                                group["cost_reportable"]
                                and model_token_pricing_available(row["model"])
                                and float(row["cost_usd"] or 0) > 0
                                and float(row["cost_inr"] or 0) > 0
                            )
                        for group in model_groups.values():
                            if not group["cost_reportable"]:
                                group["cost_inr"] = None
                                group["cost_usd"] = None
                        models_used = sorted(model_groups)
                        model_usage = list(model_groups.values())
                        turn_cost_reportable = all(
                            group["cost_reportable"] for group in model_usage
                        )
                    else:
                        groq_cost_inr = groq_cost_usd = None
                        input_tokens = output_tokens = 0
                        models_used = []
                        model_usage = []
                        turn_cost_reportable = False
                    if provider_rows and not turn_cost_reportable:
                        groq_cost_inr = groq_cost_usd = None
                    turns.append({
                        "turn": int(summary["turn_index"]),
                        "profile": str(summary["profile"]),
                        "route": str(summary["route"]),
                        "latency_ms": float(summary["latency_ms"] or 0),
                        "models": models_used,
                        "model_usage": model_usage,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "groq_model_calls": len(provider_rows),
                        "groq_token_cost_inr": groq_cost_inr,
                        "groq_token_cost_usd": groq_cost_usd,
                        "token_cost_reportable": turn_cost_reportable,
                        "created_at": str(summary["created_at"]),
                    })
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503, detail="Ledger database unavailable") from exc
        return {
            "provider": os.getenv("PARCHIAI_PROVIDER", "groq"),
            "provider_label": "Groq",
            "model": groq_model,
            "pricing_reportable": not _placeholder_fields(app.state.pricing)[
                "placeholder_pricing"
            ],
            "token_cost_scope": "Groq provider-reported model tokens only",
            "cost_scope": "Groq model-token charges only; excludes local and infrastructure allocations.",
            "turns": turns,
        }

    @app.get("/health")
    def health():
        pricing = app.state.pricing
        placeholder = _placeholder_fields(pricing)
        provider = os.getenv("PARCHIAI_PROVIDER", "groq").casefold()
        if provider == "groq":
            key_configured = bool(os.getenv("GROQ_API_KEY"))
            model_configured = bool(
                os.getenv("GROQ_MODEL")
                or os.getenv("GROQ_SMALL_MODEL")
                or os.getenv("GROQ_LARGE_MODEL")
            )
            provider_ready = key_configured and model_configured
            provider_label = "Groq"
        else:
            provider_ready = False
            provider_label = provider.title() if provider else "Unconfigured"
        return {
            "status": "ok",
            "profile": os.getenv("PROFILE", "optimized"),
            "stages": os.getenv("STAGES", "real"),
            "provider": provider,
            "provider_label": provider_label,
            "provider_ready": provider_ready,
            "warmup": getattr(app.state, "warmup", {}),
            **placeholder,
        }

    return app


app = create_app()
