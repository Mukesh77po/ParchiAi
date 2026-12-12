import json
from pathlib import Path

import pytest
import yaml

from ParchiAi.ledger import TurnLedger


def _known_pricing():
    return {
        "currency": "INR",
        "usd_to_inr": 80.0,
        "baseline_model_rationale": "test only",
        "models": {
            "small": {
                "input_per_1m_tokens_usd": 1.0,
                "output_per_1m_tokens_usd": 2.0,
            },
            "large": {
                "input_per_1m_tokens_usd": 3.0,
                "output_per_1m_tokens_usd": 6.0,
            },
            "baseline_mid": {"ref": "large"},
        },
        "embeddings": {"input_per_1m_tokens_usd": 0.0,
                       "local_compute_usd_per_1k_queries": 0.1},
        "reranker": {"local_compute_usd_per_1k_queries": 0.1},
        "vector_db": {"mode": "local_chroma", "managed_tier_usd_per_month": 0.0},
        "infra": {
            "host_hourly_usd": 1.0,
            "measured_queries_per_hour": 100.0,
            "ingestion_usd_total": 5.0,
            "assumed_corpus_queries_lifetime": 1000,
        },
    }


def _write_ledger(path: Path):
    pricing = _known_pricing()
    for profile, model in (("baseline_mid", "baseline_mid"), ("optimized", "small")):
        ledger = TurnLedger(
            f"session-{profile}", f"turn-{profile}", 1, profile, "v1.0",
            db_path=path, pricing=pricing,
        )
        ledger.record(
            "generate", model=model, input_tokens=1000, output_tokens=100,
            token_source="provider",
        )
        ledger.infra_alloc()
        ledger.ingestion_alloc()
        ledger.finalize()


def test_scale_model_uses_explicit_capacity_and_host_step_ups(tmp_path):
    from scripts.scale_model import build_scale_model

    ledger_path = tmp_path / "ledger.sqlite"
    _write_ledger(ledger_path)
    pricing_path = tmp_path / "pricing.yaml"
    pricing_path.write_text(yaml.safe_dump(_known_pricing()), encoding="utf-8")
    infra = {
        "reportable": True,
        "measurements": {
            "1": {"profile_throughput": {
                "baseline": {"queries_per_hour": 10.0},
                "optimized": {"queries_per_hour": 20.0},
            }}
        },
    }
    infra_path = tmp_path / "infra.json"
    infra_path.write_text(json.dumps(infra), encoding="utf-8")
    result = build_scale_model(
        ledger_path,
        infra_path,
        pricing_path,
        conversations_per_employee=20,
        utilization=0.7,
    )
    assert result["label"] == "MODELLED"
    assert result["reportable"] is True
    assert result["assumptions"]["conversations_per_employee_per_month"] == 20
    baseline_100k = result["scenarios"]["baseline"]["volumes"][-1]
    assert baseline_100k["hosts_needed"] == 20
    assert baseline_100k["infrastructure_cost_usd"] == pytest.approx(20 * 730)
    assert baseline_100k["cost_per_conversation_usd"] > 0
    cost_ci = baseline_100k["cost_per_conversation_usd_ci95"]
    assert 0 <= cost_ci["low"] <= cost_ci["high"]
    assert result["scenarios"]["optimized"]["volumes"][0]["hosts_needed"] == 1


def test_scale_model_keeps_costs_tbd_without_real_inputs(tmp_path):
    from scripts.scale_model import build_scale_model

    result = build_scale_model(
        tmp_path / "missing.sqlite",
        tmp_path / "missing_infra.json",
        Path("config/pricing.yaml"),
    )
    assert result["reportable"] is False
    assert result["scenarios"]["baseline"]["volumes"][0]["monthly_cost_inr"] == "TBD"
    assert result["scenarios"]["optimized"]["volumes"][-1]["hosts_needed"] == "TBD"


def test_reconcile_deck_marks_missing_metrics_tbd_and_never_copies_targets(tmp_path):
    from scripts.reconcile_deck import reconcile

    report = reconcile(
        Path("docs/deck_claims.yaml"),
        tmp_path,
        Path("config/pricing.yaml"),
    )
    assert "## baseline_cost: TBD" in report
    assert "Measured: TBD" in report
    assert "Pricing reportable: no" in report
    assert "## baseline_cost: CONFIRMED" not in report
    assert "## optimized_cost: CONFIRMED" not in report
    assert "## evaluation_size: CONFIRMED" in report
    assert "Results use a frozen set of 40 evaluation questions" in report


def test_measured_qph_config_update_changes_only_the_requested_value(tmp_path):
    from scripts.measure_infra import _update_measured_qph

    path = tmp_path / "pricing.yaml"
    original = (
        "currency: INR\n"
        "models: {small: {model: TBD}}\n"
        "infra:\n"
        "  host_hourly_usd: TBD\n"
        "  measured_queries_per_hour: TBD # measured by operator\n"
        "  ingestion_usd_total: TBD\n"
    )
    path.write_text(original, encoding="utf-8")
    _update_measured_qph(path, 1234.5)
    updated = path.read_text(encoding="utf-8")
    assert "measured_queries_per_hour: 1234.500  # measured by operator" in updated
    assert "host_hourly_usd: TBD" in updated
    assert "ingestion_usd_total: TBD" in updated


def test_baseline_sensitivity_profiles_differ_only_by_model_reference():
    from ParchiAi.config import resolve_profile

    mid = resolve_profile("baseline_mid")
    frontier = resolve_profile("baseline_frontier")
    ignored = {"_profile_name", "_disabled"}
    differences = {
        key for key in set(mid) | set(frontier)
        if key not in ignored and mid.get(key) != frontier.get(key)
    }
    assert differences == {"model"}


def test_baseline_model_aliases_resolve_from_pricing(monkeypatch):
    import ParchiAi.llm as llm

    monkeypatch.delenv("LARGE_MODEL", raising=False)
    monkeypatch.setattr(llm, "load_pricing", lambda *args, **kwargs: {
        "models": {
            "large": {"model": "provider/mid"},
            "baseline_mid": {"ref": "large"},
            "baseline_frontier": {"model": "provider/frontier"},
        }
    })
    assert llm._model_name("baseline_mid") == "provider/mid"
    assert llm._model_name("baseline_frontier") == "provider/frontier"


def test_model_warm_hooks_are_safe_in_lightweight_environment(monkeypatch):
    from ParchiAi.llm import warm_embedding_model
    import ParchiAi.rerank as rerank

    monkeypatch.setenv("PARCHIAI_EMBEDDING_BACKEND", "hash")
    assert warm_embedding_model()["backend"] == "deterministic-hash"
    monkeypatch.setattr(rerank, "_get_cross_encoder", lambda: False)
    assert rerank.warm_reranker()["backend"] == "lexical-fallback"


def test_env_file_loads_without_overriding_process_environment(tmp_path, monkeypatch):
    from ParchiAi.config import load_env_file

    monkeypatch.delenv("PARCIAI_ENV_FILE_TEST", raising=False)
    monkeypatch.setenv("PARCIAI_ENV_OVERRIDE_TEST", "from-process")
    env_file = tmp_path / ".env"
    env_file.write_text(
        'PARCIAI_ENV_FILE_TEST="from file value"\n'
        "PARCIAI_ENV_OVERRIDE_TEST=from-file\n"
        "# ignored\n",
        encoding="utf-8",
    )
    load_env_file(env_file)
    import os
    assert os.environ["PARCIAI_ENV_FILE_TEST"] == "from file value"
    assert os.environ["PARCIAI_ENV_OVERRIDE_TEST"] == "from-process"


def test_integrate_round3_has_direct_python_fallback_without_make(monkeypatch):
    from scripts import integrate

    calls = []
    monkeypatch.setattr(integrate.shutil, "which", lambda _: None)

    def fake_run(command):
        calls.append(command)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(integrate.subprocess, "run", fake_run)
    assert integrate.main(["3", "--no-make", "--llm", "fake", "--judge", "fake"]) == 0
    assert calls[0][1:] == ["scripts/measure_infra.py", "--start-api"]
    assert any("scripts/run_eval.py" in command for command in calls)
    assert calls[-1][1:] == ["scripts/definition_of_done.py"]
