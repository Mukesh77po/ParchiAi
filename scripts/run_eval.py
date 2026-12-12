"""OWNER: B — frozen-set evaluation with deterministic checks and isolated judge cost."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import PLACEHOLDER_NOTICE, load_pricing, load_settings
from ParchiAi.stats import (
    bootstrap_mean_interval,
    mcnemar_exact,
    paired_bootstrap_difference,
    wilson_interval,
)
from ParchiAi.types import STAGES, fmt_money

EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"
FROZEN_PATH = ROOT / "data" / "eval" / "FROZEN.sha256"
V2_EVAL_PATH = ROOT / "data" / "eval" / "questions_v2.jsonl"
V2_FROZEN_PATH = ROOT / "data" / "eval" / "FROZEN_v2.sha256"
RUBRIC_PATH = ROOT / "data" / "eval" / "rubric.md"
OUT_DIR = ROOT / "out"
FIXED_SEED = 2026
JUDGE_MODEL = "judge"


class EvalFreezeError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_eval_hash(path: str | Path = FROZEN_PATH) -> str | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([0-9a-fA-F]{64})(?:\s+\*?(.+))?$", stripped)
        if match:
            return match.group(1).lower()
    raise EvalFreezeError(f"No SHA-256 hash found in {file_path}")


def verify_frozen_eval(
    eval_path: str | Path = EVAL_PATH,
    frozen_path: str | Path = FROZEN_PATH,
    *,
    allow_modified: bool = False,
) -> tuple[str, str | None, bool]:
    actual = sha256_file(eval_path)
    expected = expected_eval_hash(frozen_path)
    matches = expected is not None and actual == expected
    if not matches and not allow_modified:
        reason = "freeze checksum is missing" if expected is None else "eval checksum differs"
        raise EvalFreezeError(
            f"Refusing to evaluate: {reason}. Review and freeze the eval set, or "
            "explicitly pass --allow-modified-eval."
        )
    return actual, expected, matches


def load_questions(path: str | Path = EVAL_PATH) -> list[dict[str, Any]]:
    questions = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            questions.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid evaluation JSON at line {line_no}: {exc}") from exc
    return questions


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            check=True, capture_output=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _append_test_run(log_path: Path, profile: str) -> int:
    existing: list[dict[str, Any]] = []
    if log_path.exists():
        for line_no, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid test-split log line {line_no}: {error}") from error
            if isinstance(entry, dict):
                existing.append(entry)
    if any(item.get("profile") == profile for item in existing):
        raise ValueError(
            f"test split already used for profile {profile}; the final test is one-run-only"
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "git_sha": _git_sha(),
        "flag": "--final",
    }
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return len(existing) + 1


def _test_run_count(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _ci_payload(interval):
    if interval is None:
        return None
    return {"low": interval[0], "high": interval[1], "confidence": 0.95}


def deterministic_score(item: dict[str, Any], result) -> dict[str, Any]:
    expected = item.get("expected", {})
    answer = str(getattr(result, "answer", "") or "")
    folded_answer = answer.casefold()
    required = list(expected.get("answer_contains") or [])
    contains = {phrase: phrase.casefold() in folded_answer for phrase in required}
    forbidden = list(expected.get("must_not_say") or [])
    excludes = {phrase: phrase.casefold() not in folded_answer for phrase in forbidden}
    citation = expected.get("citation") or {}
    expected_label = (
        f"{citation.get('file', '')} §{citation.get('section', '')}"
        if citation else ""
    )
    actual_citations = [str(value).strip().strip("[]") for value in
                        (getattr(result, "citations", []) or [])]
    kind = expected.get("type", "single_turn")
    citation_ok = (
        kind == "clarification"
        or not expected_label
        or expected_label in actual_citations
        or f"[{expected_label}]" in answer
    )
    if kind == "out_of_policy":
        refusal_ok = bool(getattr(result, "refused", False)) and (
            "not covered in the current policy (v1.0)" in folded_answer
        )
    else:
        refusal_ok = True
    if kind == "clarification":
        question_count = answer.count("?")
        clarification_ok = (
            bool(getattr(result, "clarification_requested", False))
            and question_count == 1
        )
    else:
        question_count = answer.count("?")
        clarification_ok = True
    correct = (
        all(contains.values())
        and all(excludes.values())
        and citation_ok
        and refusal_ok
        and clarification_ok
    )
    return {
        "correct": bool(correct),
        "answer_contains": contains,
        "must_not_say": excludes,
        "citation_correct": bool(citation_ok),
        "refusal_correct": bool(refusal_ok),
        "clarification_correct": bool(clarification_ok),
        "clarifying_question_count": question_count if kind == "clarification" else None,
        "grounded": bool(actual_citations) if kind not in {"clarification"} else True,
    }


@contextmanager
def _run_environment(
    *,
    llm_mode: str,
    temp_dir: Path,
    seed: int,
    pricing_path: Path,
    ledger_path: Path,
    disables: list[str] | None = None,
    cache_threshold: float | None = None,
):
    from ParchiAi import cache, generate, llm

    old_env = {
        key: os.environ.get(key)
        for key in (
            "STAGES", "REPLAY", "OFFLINE", "PARCHIAI_SESSION_DB",
            "PARCHIAI_LEDGER_DB", "PARCHIAI_CACHE_DB",
            "PARCHIAI_CACHE_BACKEND", "PARCHIAI_PRICING_PATH",
            "PARCHIAI_DISABLE", "PARCHIAI_CACHE_SIMILARITY",
        )
    }
    original_generate_chat = generate.chat
    original_llm_chat = llm.chat
    old_generator = getattr(generate, "_configured_llm", None)
    fake_llm = None
    os.environ["STAGES"] = "real"
    os.environ["PARCHIAI_SESSION_DB"] = str(temp_dir / "sessions.sqlite")
    os.environ["PARCHIAI_LEDGER_DB"] = str(ledger_path)
    os.environ["PARCHIAI_CACHE_DB"] = str(temp_dir / "cache.sqlite")
    os.environ["PARCHIAI_CACHE_BACKEND"] = "sqlite"
    os.environ["PARCHIAI_PRICING_PATH"] = str(pricing_path)
    if disables:
        os.environ["PARCHIAI_DISABLE"] = ",".join(disables)
    else:
        os.environ.pop("PARCHIAI_DISABLE", None)
    if cache_threshold is not None:
        os.environ["PARCHIAI_CACHE_SIMILARITY"] = str(cache_threshold)
    else:
        os.environ.pop("PARCHIAI_CACHE_SIMILARITY", None)
    cache.configure_cache("sqlite", db_path=temp_dir / "cache.sqlite")
    if llm_mode == "fake":
        from ParchiAi.llm import ChatResponse, FakeLLM, _estimate_tokens

        fake_llm = FakeLLM()
        generate.configure_generator(fake_llm)

        def deterministic_fake_chat(messages, model=None, **kwargs):
            system = "\n".join(
                str(message.get("content", ""))
                for message in messages if message.get("role") == "system"
            )
            prompt = "\n".join(str(message.get("content", "")) for message in messages)
            if "Rewrite the employee's current utterance" in system:
                try:
                    payload = json.loads(messages[-1]["content"])
                    content = str(payload.get("current_utterance", ""))
                    entities = payload.get("resolved_entities") or {}
                    if content.casefold().startswith("and ") and entities:
                        slots = ", ".join(
                            f"{key} {value}" for key, value in entities.items()
                            if value not in (None, "", [], {})
                        )
                        content = f"{content.rstrip(' ?.!')} ({slots})?"
                except (json.JSONDecodeError, IndexError, TypeError):
                    content = ""
                usage = {
                    "prompt_tokens": _estimate_tokens(messages),
                    "completion_tokens": _estimate_tokens([{"content": content}]),
                }
                return ChatResponse(content, usage, str(model or "small"), "estimated")
            if "Summarize persistent reimbursement conversation facts" in system:
                content = " ".join(prompt.split()[-100:])
                usage = {
                    "prompt_tokens": _estimate_tokens(messages),
                    "completion_tokens": _estimate_tokens([{"content": content}]),
                }
                return ChatResponse(content, usage, str(model or "small"), "estimated")
            return fake_llm.chat(messages, model=model, seed=seed, **kwargs)

        llm.chat = deterministic_fake_chat
    else:
        os.environ["STAGES"] = "real"
        if llm_mode == "replay":
            os.environ["REPLAY"] = "1"
            os.environ["OFFLINE"] = "1"
        else:
            os.environ.pop("REPLAY", None)
            os.environ.pop("OFFLINE", None)

        def seeded_generate_chat(*args, **kwargs):
            kwargs.setdefault("seed", seed)
            return original_generate_chat(*args, **kwargs)

        def seeded_llm_chat(*args, **kwargs):
            kwargs.setdefault("seed", seed)
            return original_llm_chat(*args, **kwargs)

        generate.chat = seeded_generate_chat
        llm.chat = seeded_llm_chat

    try:
        yield fake_llm
    finally:
        generate.configure_generator(old_generator)
        generate.chat = original_generate_chat
        llm.chat = original_llm_chat
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cache.reset_cache()


def _prepare_index() -> None:
    from ParchiAi.ingest import ingest
    from ParchiAi.retrieve import configure_retriever

    persist = Path(os.getenv("PARCHIAI_CHROMA_PATH", ROOT / "out" / "chroma"))
    try:
        configure_retriever(persist)
        from ParchiAi.retrieve import _get_collection

        _get_collection("v1.0")
    except (FileNotFoundError, Exception):
        ingest(
            ROOT / "data" / "policies" / "v1.0",
            persist_dir=persist,
            policy_version="v1.0",
            policy_facts_db_path=os.getenv("PARCHIAI_POLICY_FACTS_DB"),
            cost_output_path=persist.parent / "ingestion_cost.json",
        )
        configure_retriever(persist)


def _judge(
    judge_mode: str,
    question: dict[str, Any],
    answer: str,
    rubric: str,
    seed: int,
) -> tuple[dict[str, Any], int, int, str, bool]:
    if judge_mode == "none":
        return {"status": "not_run"}, 0, 0, "n/a", False
    from ParchiAi import llm

    prompt = {
        "question_id": question.get("id"),
        "question": question.get("turns", []),
        "expected": question.get("expected", {}),
        "answer": answer,
        "rubric": rubric,
        "instruction": (
            "Judge only free-text relevance, clarity, and unsupported extra claims. "
            "Do not override deterministic fact/citation scoring. Return JSON with "
            "quality: pass|partial|fail and a short reason."
        ),
    }
    messages = [
        {"role": "system", "content": "You are a strict reimbursement answer quality evaluator."},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    if judge_mode == "fake":
        from ParchiAi.llm import FakeLLM

        content = json.dumps(
            {"quality": "not_scored", "reason": "test-only fake judge"}
        )
        judge = FakeLLM({"\n".join(item["content"] for item in messages): content})
        response = judge.chat(messages, model=JUDGE_MODEL, temperature=0.0,
                              max_tokens=100, seed=seed)
    else:
        response = llm.chat(
            messages,
            model=JUDGE_MODEL,
            temperature=0.0,
            max_tokens=100,
            seed=seed,
        )
    try:
        result = json.loads(response.content)
        if not isinstance(result, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        result = {"quality": "unparsed", "reason": response.content}
    usage = response.usage or {}
    return (
        result,
        int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0),
        int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0),
        str(getattr(response, "token_source", "estimated")),
        bool(getattr(response, "replayed", False)),
    )


def _judge_cost(
    pricing: dict[str, Any],
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, float | None]:
    if pricing.get("_placeholder_pricing") or pricing.get("test_only"):
        return None, None
    models = pricing.get("models", {})
    model = models.get(JUDGE_MODEL, {}) if isinstance(models, dict) else {}
    key = JUDGE_MODEL
    visited: set[str] = set()
    while isinstance(model, dict) and model.get("ref"):
        if key in visited:
            return None, None
        visited.add(key)
        key = str(model["ref"])
        model = models.get(key, {})
    input_rate = model.get("input_per_1m_tokens_usd") if isinstance(model, dict) else None
    output_rate = model.get("output_per_1m_tokens_usd") if isinstance(model, dict) else None
    fx = pricing.get("usd_to_inr")
    if not all(isinstance(value, (int, float)) for value in (input_rate, output_rate, fx)):
        return None, None
    cost_usd = (
        input_tokens * float(input_rate) + output_tokens * float(output_rate)
    ) / 1_000_000
    return cost_usd, cost_usd * float(fx)


def _read_output_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_judge_aggregate(
    out_dir: Path,
    *,
    run_key: str,
    run_cost: dict[str, Any],
) -> None:
    path = out_dir / "judge_cost.json"
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                previous = loaded
        except (OSError, json.JSONDecodeError):
            previous = {}
    runs = [
        item for item in (previous.get("runs") or [])
        if isinstance(item, dict) and item.get("run_key") != run_key
    ]
    runs.append({"run_key": run_key, **run_cost})
    total_in = sum(int(item.get("input_tokens", 0) or 0) for item in runs)
    total_out = sum(int(item.get("output_tokens", 0) or 0) for item in runs)
    numeric_costs = [
        item.get("cost_usd") for item in runs
        if isinstance(item.get("cost_usd"), (int, float))
    ]
    numeric_inr = [
        item.get("cost_inr") for item in runs
        if isinstance(item.get("cost_inr"), (int, float))
    ]
    report = {
        "model": JUDGE_MODEL,
        "runs": runs,
        "run_count": len(runs),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": (
            sum(float(value) for value in numeric_costs)
            if len(numeric_costs) == len(runs) else "TBD"
        ),
        "cost_inr": (
            sum(float(value) for value in numeric_inr)
            if len(numeric_inr) == len(runs) else "TBD"
        ),
        "ledger_included": False,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _summary_profile(run: dict[str, Any] | None, profile: str) -> dict[str, Any]:
    if not run:
        return {"profile": profile, "available": False}
    items = run.get("items") or []
    reportable = bool(run.get("pricing_reportable"))
    cost_inr_values = [item.get("total_cost_inr") for item in items]
    cost_usd_values = [item.get("total_cost_usd") for item in items]
    mean_inr = (
        sum(cost_inr_values) / len(cost_inr_values)
        if reportable and items and all(isinstance(v, (int, float)) for v in cost_inr_values)
        else None
    )
    mean_usd = (
        sum(cost_usd_values) / len(cost_usd_values)
        if reportable and items and all(isinstance(v, (int, float)) for v in cost_usd_values)
        else None
    )
    quality_ready = bool(run.get("eval_frozen") and run.get("llm_mode") in {"live", "replay"})
    paraphrases = [item for item in items if item.get("type") == "paraphrase"]
    paraphrase_hit_rate = (
        sum(bool(item.get("cache_hit")) for item in paraphrases) / len(paraphrases) * 100
        if quality_ready and paraphrases else None
    )
    paraphrase_hits = sum(bool(item.get("cache_hit")) for item in paraphrases)
    generated = [
        stage
        for item in items
        for stage in item.get("stage_costs", [])
        if stage.get("stage") == "generate"
    ]
    small_model_handle_rate = (
        sum(stage.get("model") == "small" and not stage.get("escalated")
            for stage in generated) / len(generated) * 100
        if quality_ready and generated else None
    )
    small_handled_count = sum(
        bool(item.get("small_model_handled")) for item in items
    )
    accuracy = run.get("aggregate", {}).get("accuracy") if quality_ready else None
    node = {
        "profile": profile,
        "available": True,
        "eval_frozen": bool(run.get("eval_frozen")),
        "eval_sha256": run.get("eval_sha256"),
        "llm_mode": run.get("llm_mode"),
        "questions_evaluated": len(items),
        "mean_cost_inr_per_conversation": mean_inr,
        "mean_cost_usd_per_conversation": mean_usd,
        "mean_cost_inr_ci95": (
            (run.get("aggregate") or {}).get("mean_cost_inr_ci95")
            if reportable else None
        ),
        "mean_cost_usd_ci95": (
            (run.get("aggregate") or {}).get("mean_cost_usd_ci95")
            if reportable else None
        ),
        "accuracy": accuracy,
        "accuracy_ci95": (run.get("aggregate") or {}).get("accuracy_ci95") if quality_ready else None,
        "accuracy_by_route": (
            (run.get("aggregate") or {}).get("by_route", {})
            if quality_ready else {}
        ),
        "optimized_accuracy_percent": accuracy * 100 if accuracy is not None else None,
        "cache_hit_rate_paraphrase_percent": paraphrase_hit_rate,
        "cache_hit_rate_paraphrase_ci95": (
            _ci_payload(wilson_interval(paraphrase_hits, len(paraphrases)))
            if quality_ready and paraphrases else None
        ),
        "small_model_handle_rate_percent": small_model_handle_rate,
        "small_model_handle_rate_ci95": (
            _ci_payload(wilson_interval(small_handled_count, len(items)))
            if quality_ready and items else None
        ),
        "mean_latency_ms_per_conversation": (
            (run.get("aggregate") or {}).get("mean_latency_ms_per_conversation")
            if quality_ready else None
        ),
        "mean_latency_ms_ci95": (
            (run.get("aggregate") or {}).get("mean_latency_ms_ci95")
            if quality_ready else None
        ),
        "latency_reportable": quality_ready,
    }
    if profile == "optimized":
        node["optimized_cost_inr_per_conversation"] = mean_inr
        node["optimized_cost_usd_per_conversation"] = mean_usd
    elif profile == "baseline_mid":
        node["baseline_mid_cost_inr_per_conversation"] = mean_inr
        node["baseline_mid_cost_usd_per_conversation"] = mean_usd
        node["baseline_cost_inr_per_conversation"] = mean_inr
        node["baseline_cost_usd_per_conversation"] = mean_usd
    return node


def _write_eval_summary(out_dir: Path) -> None:
    reports = {
        profile: _read_output_json(out_dir / f"eval_{profile}.json")
        for profile in ("baseline_mid", "baseline_frontier", "optimized")
    }
    profiles = {
        profile: _summary_profile(
            reports[profile], profile
        )
        for profile in ("baseline_mid", "baseline_frontier", "optimized")
    }
    baseline_run, optimized_run = reports["baseline_mid"], reports["optimized"]
    paired_accuracy = None
    paired_cost_saving_inr = None
    paired_cost_saving_usd = None
    paired_frontier_accuracy = None
    paired_frontier_cost_saving_inr = None
    paired_frontier_cost_saving_usd = None
    pairing_issue = None
    if baseline_run and optimized_run:
        baseline_items = {item["id"]: item for item in baseline_run.get("items", [])}
        optimized_items = {item["id"]: item for item in optimized_run.get("items", [])}
        if set(baseline_items) != set(optimized_items):
            pairing_issue = "profile runs do not contain exactly the same question IDs"
            common = []
        else:
            common = sorted(baseline_items)
        if common:
            base_correct = [
                bool(baseline_items[qid].get("deterministic", {}).get("correct"))
                for qid in common
            ]
            optimized_correct = [
                bool(optimized_items[qid].get("deterministic", {}).get("correct"))
                for qid in common
            ]
            if (
                baseline_run.get("eval_frozen")
                and optimized_run.get("eval_frozen")
                and baseline_run.get("llm_mode") in {"live", "replay"}
                and optimized_run.get("llm_mode") in {"live", "replay"}
            ):
                accuracy_comparison = paired_bootstrap_difference(
                    base_correct, optimized_correct
                )
                if accuracy_comparison is not None:
                    paired_accuracy = {
                        "n": len(common),
                        "difference_optimized_minus_baseline": accuracy_comparison[0],
                        "ci95": _ci_payload(accuracy_comparison[1]),
                        "mcnemar_exact_p": mcnemar_exact(base_correct, optimized_correct),
                    }
            if baseline_run.get("pricing_reportable") and optimized_run.get("pricing_reportable"):
                try:
                    base_inr = [float(baseline_items[q]["total_cost_inr"]) for q in common]
                    opt_inr = [float(optimized_items[q]["total_cost_inr"]) for q in common]
                    base_usd = [float(baseline_items[q]["total_cost_usd"]) for q in common]
                    opt_usd = [float(optimized_items[q]["total_cost_usd"]) for q in common]
                    inr_delta = paired_bootstrap_difference(opt_inr, base_inr)
                    usd_delta = paired_bootstrap_difference(opt_usd, base_usd)
                    if inr_delta and usd_delta:
                        paired_cost_saving_inr = {
                            "n": len(common), "mean": inr_delta[0],
                            "ci95": _ci_payload(inr_delta[1]),
                        }
                        paired_cost_saving_usd = {
                            "n": len(common), "mean": usd_delta[0],
                            "ci95": _ci_payload(usd_delta[1]),
                        }
                except (TypeError, ValueError):
                    pass
    frontier_run = reports["baseline_frontier"]
    if frontier_run and optimized_run:
        frontier_items = {item["id"]: item for item in frontier_run.get("items", [])}
        optimized_items = {item["id"]: item for item in optimized_run.get("items", [])}
        if set(frontier_items) == set(optimized_items) and frontier_items:
            common_frontier = sorted(frontier_items)
            frontier_correct = [
                bool(frontier_items[qid].get("deterministic", {}).get("correct"))
                for qid in common_frontier
            ]
            optimized_frontier_correct = [
                bool(optimized_items[qid].get("deterministic", {}).get("correct"))
                for qid in common_frontier
            ]
            if (
                frontier_run.get("eval_frozen")
                and optimized_run.get("eval_frozen")
                and frontier_run.get("llm_mode") in {"live", "replay"}
                and optimized_run.get("llm_mode") in {"live", "replay"}
            ):
                frontier_accuracy = paired_bootstrap_difference(
                    frontier_correct, optimized_frontier_correct
                )
                if frontier_accuracy:
                    paired_frontier_accuracy = {
                        "n": len(common_frontier),
                        "difference_optimized_minus_baseline": frontier_accuracy[0],
                        "ci95": _ci_payload(frontier_accuracy[1]),
                        "mcnemar_exact_p": mcnemar_exact(
                            frontier_correct, optimized_frontier_correct
                        ),
                    }
            if (
                frontier_run.get("pricing_reportable")
                and optimized_run.get("pricing_reportable")
            ):
                try:
                    frontier_inr = [float(frontier_items[q]["total_cost_inr"]) for q in common_frontier]
                    optimized_inr = [float(optimized_items[q]["total_cost_inr"]) for q in common_frontier]
                    frontier_usd = [float(frontier_items[q]["total_cost_usd"]) for q in common_frontier]
                    optimized_usd = [float(optimized_items[q]["total_cost_usd"]) for q in common_frontier]
                    inr_saving = paired_bootstrap_difference(optimized_inr, frontier_inr)
                    usd_saving = paired_bootstrap_difference(optimized_usd, frontier_usd)
                    if inr_saving and usd_saving:
                        paired_frontier_cost_saving_inr = {
                            "n": len(common_frontier), "mean": inr_saving[0],
                            "ci95": _ci_payload(inr_saving[1]),
                        }
                        paired_frontier_cost_saving_usd = {
                            "n": len(common_frontier), "mean": usd_saving[0],
                            "ci95": _ci_payload(usd_saving[1]),
                        }
                except (KeyError, TypeError, ValueError):
                    pass
        else:
            pairing_issue = "profile runs do not contain exactly the same question IDs"
    summary = {
        "profiles": profiles,
        "savings_percent": None,
        "paired_accuracy_optimized_minus_baseline_mid": paired_accuracy,
        "paired_accuracy_optimized_minus_baseline_frontier": paired_frontier_accuracy,
        "paired_cost_saving_baseline_mid_minus_optimized_inr": paired_cost_saving_inr,
        "paired_cost_saving_baseline_mid_minus_optimized_usd": paired_cost_saving_usd,
        "paired_cost_saving_baseline_frontier_minus_optimized_inr": paired_frontier_cost_saving_inr,
        "paired_cost_saving_baseline_frontier_minus_optimized_usd": paired_frontier_cost_saving_usd,
        "paired_comparison_issue": pairing_issue,
        "eval_file": (
            optimized_run.get("eval_file")
            if optimized_run else str(EVAL_PATH.relative_to(ROOT))
        ),
        "split": optimized_run.get("split", "dev") if optimized_run else "dev",
        "eval_frozen_sha256": (
            optimized_run.get("frozen_sha256")
            if optimized_run else expected_eval_hash(FROZEN_PATH)
        ),
        "eval_frozen": bool(
            profiles["optimized"].get("eval_frozen")
            and profiles["baseline_mid"].get("eval_frozen")
            and profiles["baseline_frontier"].get("eval_frozen")
        ),
        "quality_reportable": all(
            bool(report and report.get("eval_frozen")
                 and report.get("llm_mode") in {"live", "replay"})
            for report in reports.values()
        ),
        "pricing_reportable": all(
            bool(report and report.get("pricing_reportable"))
            for report in reports.values()
        ),
        "test_split_run_count": _test_run_count(out_dir / "test_split_runs.log"),
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_eval_evidence(report: dict[str, Any], out_dir: Path) -> None:
    """Write DOD/Evidence-friendly answer and quality artifacts for base optimized."""
    if report.get("profile") != "optimized" or report.get("disable"):
        return
    answer_path = out_dir / "eval_answers.jsonl"
    with answer_path.open("w", encoding="utf-8") as stream:
        for item in report.get("items", []):
            stream.write(json.dumps({
                "question_id": item.get("id"),
                "type": item.get("type"),
                "answer": item.get("answer", ""),
                "citations": item.get("citations", []),
                "refused": bool(item.get("refused")),
                "clarification_requested": bool(item.get("clarification_requested")),
                "deterministic": item.get("deterministic", {}),
            }, ensure_ascii=False) + "\n")
    aggregate = report.get("aggregate", {})
    complete = (
        aggregate.get("count") == report.get("expected_question_count")
        and bool(report.get("eval_frozen"))
    )
    reportable = (
        complete
        and report.get("llm_mode") in {"live", "replay"}
    )
    quality = {
        "profile": report.get("profile"),
        "reportable": bool(reportable),
        "test_only": not bool(reportable),
        "llm_mode": report.get("llm_mode"),
        "eval_frozen": bool(report.get("eval_frozen")),
        "questions_evaluated": aggregate.get("count", 0),
        "split": report.get("split", "dev"),
        "accuracy": aggregate.get("accuracy") if reportable else None,
        "accuracy_ci95": aggregate.get("accuracy_ci95") if reportable else None,
        "groundedness": aggregate.get("grounded") if reportable else None,
        "grounded_ci95": aggregate.get("grounded_ci95") if reportable else None,
        "by_type": aggregate.get("by_type", {}),
        "by_route": aggregate.get("by_route", {}) if reportable else {},
        "refusal_correctness": (
            aggregate.get("by_type", {}).get("out_of_policy", {}).get("correct", 0)
            / max(1, aggregate.get("by_type", {}).get("out_of_policy", {}).get("count", 0))
            if reportable else None
        ),
        "clarification_correctness": (
            aggregate.get("by_type", {}).get("clarification", {}).get("correct", 0)
            / max(1, aggregate.get("by_type", {}).get("clarification", {}).get("count", 0))
            if reportable else None
        ),
        "note": "Only complete, frozen live/replay evaluation is reportable.",
    }
    (out_dir / "quality_report.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def evaluate(
    *,
    profile: str,
    limit: int | None = None,
    disables: list[str] | None = None,
    llm_mode: str = "fake",
    judge_mode: str = "fake",
    seed: int = FIXED_SEED,
    split: str = "dev",
    final: bool = False,
    allow_modified_eval: bool = False,
    eval_path: Path | None = None,
    frozen_path: Path | None = None,
    pricing_path: Path | None = None,
    ledger_path: Path | None = None,
    cache_threshold: float | None = None,
    output_dir: Path | None = None,
    save_output: bool = True,
) -> dict[str, Any]:
    if split not in {"dev", "test"}:
        raise ValueError("--split must be dev or test")
    if split == "test" and not final:
        raise ValueError("--split test requires --final")
    if split == "dev" and final:
        raise ValueError("--final is valid only with --split test")
    eval_path = Path(eval_path) if eval_path else (
        V2_EVAL_PATH if split == "test" else EVAL_PATH
    )
    is_v2 = eval_path.name == "questions_v2.jsonl"
    if split == "test" and not is_v2:
        raise ValueError("held-out test runs are only allowed on questions_v2.jsonl")
    if split == "test" and limit is not None:
        raise ValueError("final held-out test runs must include the complete split (no --limit)")
    frozen_path = Path(frozen_path) if frozen_path else (
        V2_FROZEN_PATH if is_v2 else FROZEN_PATH
    )
    actual_hash, expected_hash, hash_matches = verify_frozen_eval(
        eval_path, frozen_path, allow_modified=allow_modified_eval
    )
    if split == "test" and not hash_matches:
        raise ValueError("held-out test runs require the human-approved frozen v2 checksum")
    if split == "test" and llm_mode not in {"live", "replay"}:
        raise ValueError("held-out test runs require --llm live or --llm replay")
    questions = load_questions(eval_path)
    if is_v2:
        questions = [item for item in questions if item.get("split") == split]
    elif split == "test":
        raise ValueError("v1 questions are dev-only; the held-out test is v2-only")
    if not questions:
        raise ValueError(f"No {split} questions found in {eval_path}")
    expected_question_count = len(questions)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        questions = questions[:limit]
    pricing_path = pricing_path or Path(os.getenv("PARCHIAI_PRICING_PATH", ROOT / "config" / "pricing.yaml"))
    pricing = load_pricing(pricing_path, enforce=True)
    settings = load_settings()
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")
    random.seed(seed)
    from ParchiAi import generate, memory
    from ParchiAi.pipeline import run_turn

    details = []
    judge_tokens_in = 0
    judge_tokens_out = 0
    judge_sources: Counter[str] = Counter()
    judge_rows = 0
    judge_replayed_rows = 0
    stage_totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                 "cost_inr": 0.0, "latency_ms": 0.0, "rows": 0}
    )
    placeholder = bool(pricing.get("_placeholder_pricing") or pricing.get("test_only"))
    cost_reportable = not placeholder and llm_mode in {"live", "replay"}
    active_output_dir = output_dir or OUT_DIR
    test_run_count = _test_run_count(active_output_dir / "test_split_runs.log")
    if split == "test":
        test_run_count = _append_test_run(
            active_output_dir / "test_split_runs.log", profile
        )

    # TurnLedger currently relies on sqlite connection finalizers; tolerate an
    # occasional Windows lock during best-effort cleanup of this isolated test DB.
    with tempfile.TemporaryDirectory(
        prefix="parchia-eval-", ignore_cleanup_errors=True
    ) as temporary:
        temp_dir = Path(temporary)
        active_ledger_path = ledger_path or (
            OUT_DIR / "ledger.sqlite"
            if llm_mode in {"live", "replay"}
            else temp_dir / "ledger.sqlite"
        )
        with _run_environment(
            llm_mode=llm_mode,
            temp_dir=temp_dir,
            seed=seed,
            pricing_path=pricing_path,
            ledger_path=active_ledger_path,
            disables=disables,
            cache_threshold=cache_threshold,
        ):
            _prepare_index()
            for question in questions:
                profile_data = question.get("profile") or {}
                session_id = f"eval-{question.get('id', uuid.uuid4())}-{uuid.uuid4()}"
                memory.create_session(
                    session_id=session_id,
                    employee_id=f"eval-{question.get('id', 'unknown')}",
                    grade=str(profile_data.get("grade", "L2")),
                    home_city=str(profile_data.get("home_city", "Bengaluru")),
                    policy_version=str(settings.get("policy_version", "v1.0")),
                    db_path=temp_dir / "sessions.sqlite",
                )
                turn_results = []
                for turn in question.get("turns") or []:
                    result = run_turn(
                        session_id,
                        str(turn),
                        profile,
                        shadow=False,
                    )
                    turn_results.append(result)
                    for cost in result.stage_costs:
                        aggregate = stage_totals[cost.stage]
                        aggregate["input_tokens"] += cost.input_tokens
                        aggregate["output_tokens"] += cost.output_tokens
                        aggregate["cost_usd"] += cost.cost_usd
                        aggregate["cost_inr"] += cost.cost_inr
                        aggregate["latency_ms"] += cost.latency_ms
                        aggregate["rows"] += 1
                final = turn_results[-1]
                deterministic = deterministic_score(question, final)
                generation_costs = [
                    stage for turn_result in turn_results
                    for stage in turn_result.stage_costs
                    if stage.stage == "generate"
                ]
                small_model_handled = bool(generation_costs) and all(
                    stage.model == "small" and not stage.escalated
                    for stage in generation_costs
                )
                kind = question["expected"].get("type", "unknown")
                should_judge = (
                    judge_mode != "none"
                    and kind not in {"out_of_policy", "clarification"}
                    and deterministic["correct"]
                )
                if should_judge:
                    free_text_judge, input_tokens, output_tokens, source, judge_replayed = _judge(
                        judge_mode, question, final.answer, rubric, seed
                    )
                    judge_rows += 1
                    judge_replayed_rows += int(judge_replayed)
                    judge_tokens_in += input_tokens
                    judge_tokens_out += output_tokens
                    judge_sources[source] += 1
                else:
                    free_text_judge = {
                        "status": "not_run",
                        "reason": "deterministic gate failed or answer is refusal/clarification",
                    }
                    input_tokens = output_tokens = 0
                    source = "n/a"
                    judge_replayed = False
                model_call_rows = [
                    stage
                    for turn in turn_results
                    for stage in turn.stage_costs
                    if stage.model is not None
                    and stage.stage in {"rewrite", "generate", "context_compress"}
                ]
                if llm_mode == "replay":
                    item_replayed = all(
                        bool(stage.meta.get("replayed"))
                        for stage in model_call_rows
                    )
                elif llm_mode == "fake":
                    item_replayed = False
                else:
                    item_replayed = False
                details.append({
                    "id": question["id"],
                    "type": question["expected"].get("type", "unknown"),
                    "split": question.get("split", "dev"),
                    "route": getattr(final, "route", "llm"),
                    "question": list(question.get("turns") or []),
                    "source_fact_ids": list(question.get("source_fact_ids") or []),
                    "profile_data": dict(question.get("profile") or {}),
                    "expected": dict(question.get("expected") or {}),
                    "turn_count": len(turn_results),
                    "total_latency_ms": sum(
                        float(getattr(turn, "latency_ms", 0.0) or 0.0)
                        for turn in turn_results
                    ),
                    "turn_routes": [
                        "tier0" if getattr(turn, "route", "llm") == "tier0" else "llm"
                        for turn in turn_results
                    ],
                    "answer": final.answer,
                    "citations": final.citations,
                    "entities": final.entities,
                    "refused": final.refused,
                    "clarification_requested": final.clarification_requested,
                    "cache_hit": any(turn.cache_hit for turn in turn_results),
                    "trace": {
                        "turns": [dict(getattr(turn, "trace", {}) or {}) for turn in turn_results],
                        "retrieved_ids": list(dict.fromkeys(
                            item.get("id")
                            for turn in turn_results
                            for item in (getattr(turn, "trace", {}) or {}).get("retrieved_chunks", [])
                            if item.get("id")
                        )),
                        "retrieved_chunks": [
                            item
                            for turn in turn_results
                            for item in (getattr(turn, "trace", {}) or {}).get("retrieved_chunks", [])
                        ],
                        "reranked_ids": list(dict.fromkeys(
                            item.get("id")
                            for turn in turn_results
                            for item in (getattr(turn, "trace", {}) or {}).get("reranked_chunks", [])
                            if item.get("id")
                        )),
                        "reranked_chunks": [
                            item
                            for turn in turn_results
                            for item in (getattr(turn, "trace", {}) or {}).get("reranked_chunks", [])
                        ],
                        "retrieval_accepted": any(
                            bool((getattr(turn, "trace", {}) or {}).get("retrieval_accepted"))
                            for turn in turn_results
                        ),
                        "route": (getattr(final, "trace", {}) or {}).get("route"),
                        "cache_hit": any(turn.cache_hit for turn in turn_results),
                        "verify_outcome": (getattr(final, "trace", {}) or {}).get("verify_outcome"),
                        "final_answer": final.answer,
                    },
                    "small_model_handled": small_model_handled,
                    "replayed": item_replayed,
                    "deterministic": deterministic,
                    "free_text_judge": free_text_judge,
                    "stage_costs": [
                        {
                            "stage": cost.stage,
                            "model": cost.model,
                            "input_tokens": cost.input_tokens,
                            "output_tokens": cost.output_tokens,
                            "token_source": cost.token_source,
                            "latency_ms": cost.latency_ms,
                            "cache_hit": cost.cache_hit,
                            "escalated": cost.escalated,
                            "cost_usd": cost.cost_usd if cost_reportable else None,
                            "cost_inr": cost.cost_inr if cost_reportable else None,
                        }
                        for result in turn_results for cost in result.stage_costs
                    ],
                    "cost_reportable": cost_reportable,
                    "total_cost_usd": sum(
                        result.total_cost_usd for result in turn_results
                    ) if cost_reportable else None,
                    "total_cost_inr": sum(
                        result.total_cost_inr for result in turn_results
                    ) if cost_reportable else None,
                })
            generate.configure_generator(None)

    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "correct": 0, "grounded": 0,
                 "refusal_correct": 0, "clarification_correct": 0}
    )
    for item in details:
        stats = by_type[item["type"]]
        stats["count"] += 1
        stats["correct"] += int(item["deterministic"]["correct"])
        stats["grounded"] += int(item["deterministic"]["grounded"])
        stats["refusal_correct"] += int(item["deterministic"]["refusal_correct"])
        stats["clarification_correct"] += int(item["deterministic"]["clarification_correct"])
    for values in by_type.values():
        values["accuracy_ci95"] = _ci_payload(wilson_interval(
            int(values["correct"]), int(values["count"])
        ))
    by_route: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "correct": 0}
    )
    route_turn_counts = Counter({"tier0": 0, "llm": 0})
    for item in details:
        route_name = "tier0" if item.get("route") == "tier0" else "llm"
        by_route[route_name]["count"] += 1
        by_route[route_name]["correct"] += int(item["deterministic"]["correct"])
        for turn_route in item.get("turn_routes", []):
            route_turn_counts["tier0" if turn_route == "tier0" else "llm"] += 1
    for values in by_route.values():
        values["accuracy"] = (
            values["correct"] / values["count"] if values["count"] else None
        )
        values["accuracy_ci95"] = _ci_payload(wilson_interval(
            int(values["correct"]), int(values["count"])
        ))
    correct_total = sum(int(item["deterministic"]["correct"]) for item in details)
    grounded_total = sum(int(item["deterministic"]["grounded"]) for item in details)
    accuracy_ci = _ci_payload(wilson_interval(correct_total, len(details)))
    grounded_ci = _ci_payload(wilson_interval(grounded_total, len(details)))
    aggregate = {
        "count": len(details),
        "correct": correct_total,
        "accuracy": (
            correct_total / len(details)
            if details else None
        ),
        "accuracy_ci95": accuracy_ci,
        "grounded_ci95": grounded_ci,
        "grounded": (
            grounded_total / len(details)
            if details else None
        ),
        "by_type": dict(by_type),
        "by_route": dict(by_route),
        "route_turns": {
            "tier0": route_turn_counts["tier0"],
            "llm": route_turn_counts["llm"],
            "total": sum(route_turn_counts.values()),
            "tier0_share": (
                route_turn_counts["tier0"] / sum(route_turn_counts.values())
                if sum(route_turn_counts.values()) else None
            ),
            "tier0_share_ci95": _ci_payload(wilson_interval(
                route_turn_counts["tier0"], sum(route_turn_counts.values())
            )),
        },
    }
    latency_samples = [
        float(item.get("total_latency_ms", 0.0) or 0.0)
        for item in details
    ]
    aggregate["mean_latency_ms_per_conversation"] = (
        sum(latency_samples) / len(latency_samples) if latency_samples else None
    )
    aggregate["mean_latency_ms_ci95"] = (
        _ci_payload(bootstrap_mean_interval(latency_samples, seed=seed))
        if latency_samples else None
    )
    aggregate["latency_reportable"] = bool(
        llm_mode in {"live", "replay"} and hash_matches
    )
    paraphrases = [item for item in details if item.get("type") == "paraphrase"]
    live_quality = llm_mode in {"live", "replay"} and hash_matches
    aggregate["paraphrase_count"] = len(paraphrases)
    aggregate["paraphrase_cache_hits"] = sum(
        bool(item.get("cache_hit")) for item in paraphrases
    )
    aggregate["cache_hit_rate_paraphrase_percent"] = (
        aggregate["paraphrase_cache_hits"] / len(paraphrases) * 100
        if live_quality and paraphrases else None
    )
    aggregate["small_model_handled_questions"] = sum(
        bool(item.get("small_model_handled")) for item in details
    )
    aggregate["small_model_handle_rate_percent"] = (
        aggregate["small_model_handled_questions"] / len(details) * 100
        if live_quality and details else None
    )
    for stage in STAGES:
        stage_inr: list[float] = []
        stage_usd: list[float] = []
        if cost_reportable:
            for item in details:
                matching = [
                    row for row in item.get("stage_costs", [])
                    if row.get("stage") == stage
                    and isinstance(row.get("cost_inr"), (int, float))
                    and isinstance(row.get("cost_usd"), (int, float))
                ]
                if matching:
                    stage_inr.append(sum(float(row["cost_inr"]) for row in matching))
                    stage_usd.append(sum(float(row["cost_usd"]) for row in matching))
        values = stage_totals[stage]
        values["mean_cost_inr_per_conversation"] = (
            sum(stage_inr) / len(stage_inr) if stage_inr else None
        )
        values["mean_cost_usd_per_conversation"] = (
            sum(stage_usd) / len(stage_usd) if stage_usd else None
        )
        values["mean_cost_inr_ci95"] = _ci_payload(
            bootstrap_mean_interval(stage_inr, seed=seed) if stage_inr else None
        )
        values["mean_cost_usd_ci95"] = _ci_payload(
            bootstrap_mean_interval(stage_usd, seed=seed) if stage_usd else None
        )
    if cost_reportable and details:
        conversation_cost_inr = [float(item["total_cost_inr"]) for item in details]
        conversation_cost_usd = [float(item["total_cost_usd"]) for item in details]
        aggregate["mean_cost_inr_per_conversation"] = sum(
            conversation_cost_inr
        ) / len(details)
        aggregate["mean_cost_usd_per_conversation"] = sum(
            conversation_cost_usd
        ) / len(details)
        aggregate["mean_cost_inr_ci95"] = _ci_payload(
            bootstrap_mean_interval(conversation_cost_inr, seed=seed)
        )
        aggregate["mean_cost_usd_ci95"] = _ci_payload(
            bootstrap_mean_interval(conversation_cost_usd, seed=seed)
        )
    else:
        aggregate["mean_cost_inr_per_conversation"] = None
        aggregate["mean_cost_usd_per_conversation"] = None
        aggregate["mean_cost_inr_ci95"] = None
        aggregate["mean_cost_usd_ci95"] = None
    judge_usd, judge_inr = (
        _judge_cost(pricing, judge_tokens_in, judge_tokens_out)
        if judge_mode in {"live", "replay"} else (None, None)
    )
    report = {
        "profile": profile,
        "split": split,
        "expected_question_count": expected_question_count,
        "test_split_run_count": test_run_count,
        "disable": list(disables or []),
        "cache_similarity": cache_threshold,
        "llm_mode": llm_mode,
        "offline": llm_mode == "replay",
        "seed": seed,
        "temperature": 0.0,
        "eval_file": str(Path(eval_path).relative_to(ROOT)) if Path(eval_path).is_relative_to(ROOT) else str(eval_path),
        "eval_sha256": actual_hash,
        "frozen_sha256": expected_hash,
        "eval_frozen": bool(hash_matches),
        "allow_modified_eval": bool(allow_modified_eval and not hash_matches),
        "pricing_reportable": cost_reportable,
        "ledger_path": (
            str(ledger_path or OUT_DIR / "ledger.sqlite")
            if llm_mode in {"live", "replay"} else "temporary test ledger"
        ),
        "pricing_notice": (
            PLACEHOLDER_NOTICE if placeholder else
            ("FakeLLM run — cost not reportable" if llm_mode == "fake" else "")
        ),
        "aggregate": aggregate,
        "stage_totals": {
            stage: ({
                **{key: value for key, value in values.items() if key not in {"cost_usd", "cost_inr"}}
            } | ({"cost_usd": "TBD", "cost_inr": "TBD"} if not cost_reportable else {
                "cost_usd": values["cost_usd"], "cost_inr": values["cost_inr"]
            }))
            for stage, values in stage_totals.items()
        },
        "items": details,
        "judge": {
            "model": (
                pricing.get("models", {}).get(JUDGE_MODEL, {}).get("model", JUDGE_MODEL)
                if judge_mode != "none" else None
            ),
            "model_alias": JUDGE_MODEL if judge_mode != "none" else None,
            "mode": judge_mode,
            "rows": judge_rows,
            "input_tokens": judge_tokens_in,
            "output_tokens": judge_tokens_out,
            "token_sources": dict(judge_sources),
            "replayed_calls": judge_replayed_rows,
            "cost_usd": judge_usd if judge_usd is not None else "TBD",
            "cost_inr": judge_inr if judge_inr is not None else "TBD",
            "cost_file": "out/judge_cost.json",
            "ledger_included": False,
        },
    }
    if save_output:
        destination = output_dir or OUT_DIR
        destination.mkdir(parents=True, exist_ok=True)
        name = f"eval_{profile}"
        if disables:
            name += "_" + "_".join(disables)
        output_path = destination / f"{name}.json"
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        run_key = ":".join(
            (
                split,
                profile,
                ",".join(disables or []),
                llm_mode,
                judge_mode,
                str(seed),
                str(limit or "all"),
                actual_hash,
            )
        )
        _write_judge_aggregate(
            destination,
            run_key=run_key,
            run_cost=report["judge"],
        )
        _write_eval_summary(destination)
        _write_eval_evidence(report, destination)
    return report


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    profile_names = tuple(sorted(load_settings().get("profiles", {})))
    parser.add_argument(
        "--profile", choices=profile_names, default="optimized",
        help="named operating point from config/settings.yaml",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--disable", action="append", default=[])
    parser.add_argument("--llm", choices=("fake", "live", "replay"), default="fake")
    parser.add_argument("--judge", choices=("fake", "live", "replay", "none"), default="fake")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--final", action="store_true",
        help="required to consume the held-out v2 test split; one run per profile",
    )
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--allow-modified-eval", action="store_true")
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--out-dir", type=Path, help="destination for isolated eval artifacts")
    parser.add_argument("--cache-threshold", type=float)
    args = parser.parse_args(argv)
    selected_eval = args.eval or (
        V2_EVAL_PATH if args.split == "test" else EVAL_PATH
    )
    selected_frozen = args.frozen or (
        V2_FROZEN_PATH if selected_eval.name == "questions_v2.jsonl" else FROZEN_PATH
    )
    try:
        report = evaluate(
            profile=args.profile,
            limit=args.limit,
            disables=args.disable,
            llm_mode=args.llm,
            judge_mode=args.judge,
            seed=args.seed,
            split=args.split,
            final=args.final,
            allow_modified_eval=args.allow_modified_eval,
            eval_path=selected_eval,
            frozen_path=selected_frozen,
            pricing_path=args.pricing,
            ledger_path=args.ledger,
            cache_threshold=args.cache_threshold,
            output_dir=args.out_dir,
        )
    except (EvalFreezeError, RuntimeError, ValueError, OSError) as exc:
        print(f"Eval failed: {exc}", file=sys.stderr)
        return 1
    accuracy = report["aggregate"]["accuracy"]
    accuracy_interval = report["aggregate"].get("accuracy_ci95")
    accuracy_text = (
        f"{accuracy:.1%} (95% Wilson CI "
        f"{accuracy_interval['low']:.1%}–{accuracy_interval['high']:.1%})"
        if isinstance(accuracy, (int, float)) and isinstance(accuracy_interval, dict)
        else "TBD"
    )
    artifact_location = (args.out_dir or OUT_DIR) / f"eval_{report['profile']}.json"
    print(
        f"Eval completed: {report['aggregate']['count']} questions, "
        f"{report['aggregate']['correct']} deterministic-correct, "
        f"accuracy={accuracy_text} "
        f"({artifact_location})"
    )
    route_turns = report["aggregate"].get("route_turns") or {}
    if route_turns.get("total"):
        print(
            f"Tier-0 handled {route_turns['tier0']}/{route_turns['total']} "
            f"dev/test user turns ({route_turns['tier0_share']:.1%}); "
            "normal route handled the remainder"
        )
    for route_name, route_values in report["aggregate"].get("by_route", {}).items():
        interval = route_values.get("accuracy_ci95")
        route_accuracy = route_values.get("accuracy")
        route_display = (
            f"{route_accuracy:.1%} (95% Wilson CI "
            f"{interval['low']:.1%}–{interval['high']:.1%})"
            if isinstance(route_accuracy, (int, float)) and isinstance(interval, dict)
            else "TBD"
        )
        print(
            f"{route_name} final-answer accuracy: {route_values['correct']}/"
            f"{route_values['count']} = {route_display}"
        )
    if report["pricing_notice"]:
        print(report["pricing_notice"])
    print(f"Eval hash: {report['eval_sha256']} (frozen={report['eval_frozen']})")
    print(f"Judge calls: {report['judge']['rows']} (separate ledger: out/judge_cost.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
