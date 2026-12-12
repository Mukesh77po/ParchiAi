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

    @app.get("/health")
    def health():
        pricing = app.state.pricing
        placeholder = _placeholder_fields(pricing)
        return {
            "status": "ok",
            "profile": os.getenv("PROFILE", "optimized"),
            "stages": os.getenv("STAGES", "real"),
            "warmup": getattr(app.state, "warmup", {}),
            **placeholder,
        }

    return app


app = create_app()
