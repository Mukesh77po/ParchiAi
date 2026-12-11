import csv

import pytest

from ParchiAi.config import load_pricing
from ParchiAi.ledger import PricingUnavailableError, TurnLedger


def _known_pricing():
    return {
        "usd_to_inr": 80.0,
        "models": {
            "small": {
                "input_per_1m_tokens_usd": 2.0,
                "output_per_1m_tokens_usd": 6.0,
            }
        },
        "embeddings": {"local_compute_usd_per_1k_queries": 0.5},
        "reranker": {"local_compute_usd_per_1k_queries": 1.0},
        "infra": {
            "host_hourly_usd": 1.0,
            "measured_queries_per_hour": 100.0,
            "ingestion_usd_total": 10.0,
            "assumed_corpus_queries_lifetime": 1000,
        },
    }


def test_provider_tokens_are_priced_and_summary_is_added(tmp_path):
    ledger = TurnLedger(
        "session", "turn", 1, "optimized", "v1.0",
        db_path=tmp_path / "ledger.sqlite", pricing=_known_pricing(),
    )
    cost = ledger.record(
        "generate", model="small", input_tokens=1000, output_tokens=500,
        token_source="provider",
    )
    assert cost.cost_usd == pytest.approx(0.005)
    assert cost.cost_inr == pytest.approx(0.4)
    summary = ledger.finalize()
    assert summary.cost_usd == pytest.approx(0.005)
    assert ledger.totals() == pytest.approx({"cost_usd": 0.005, "cost_inr": 0.4})


def test_allocation_helpers_use_configured_formulas(tmp_path):
    ledger = TurnLedger("s", "t", 1, db_path=tmp_path / "ledger.sqlite",
                        pricing=_known_pricing())
    infra = ledger.infra_alloc()
    ingestion = ledger.ingestion_alloc()
    assert infra.cost_usd == pytest.approx(0.01)
    assert ingestion.cost_usd == pytest.approx(0.01)


def test_shadow_rows_are_excluded_from_turn_totals(tmp_path):
    ledger = TurnLedger("s", "shadow-turn", 1, shadow=True,
                        db_path=tmp_path / "ledger.sqlite", pricing=_known_pricing())
    ledger.record("generate", model="small", input_tokens=1000, token_source="provider")
    ledger.finalize()
    assert ledger.totals() == {"cost_usd": 0.0, "cost_inr": 0.0}


def test_csv_export_refuses_placeholder_pricing(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PLACEHOLDER_PRICING", "1")
    pricing = load_pricing(enforce=False)
    ledger = TurnLedger("s", "t", 1, db_path=tmp_path / "ledger.sqlite", pricing=pricing)
    with pytest.raises(PricingUnavailableError, match="PLACEHOLDER PRICING"):
        ledger.export_csv(tmp_path / "ledger.csv")


def test_csv_export_has_frozen_columns_with_known_prices(tmp_path):
    ledger = TurnLedger("s", "t", 1, db_path=tmp_path / "ledger.sqlite",
                        pricing=_known_pricing())
    ledger.record("generate", model="small", input_tokens=1, token_source="provider")
    ledger.finalize()
    destination = ledger.export_csv(tmp_path / "ledger.csv")
    with destination.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream))
    assert header == [
        "id", "session_id", "turn_id", "turn_index", "stage", "model",
        "input_tokens", "output_tokens", "units", "unit_name", "unit_price_usd",
        "cost_usd", "cost_inr", "latency_ms", "cache_hit", "escalated",
        "token_source", "shadow", "profile", "policy_version", "created_at",
    ]
