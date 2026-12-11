"""OWNER: B — frozen-set evaluation with deterministic checks and isolated judge cost."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ParchiAi.config import PLACEHOLDER_NOTICE, load_pricing, load_settings
from ParchiAi.types import STAGES, fmt_money

EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"
FROZEN_PATH = ROOT / "data" / "eval" / "FROZEN.sha256"
RUBRIC_PATH = ROOT / "data" / "eval" / "rubric.md"
OUT_DIR = ROOT / "out"
FIXED_SEED = 2026
JUDGE_MODEL = "large"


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
    os.environ["PARCHIAI_LEDGER_DB"] = str(temp_dir / "ledger.sqlite")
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

    persist = ROOT / "out" / "chroma"
    try:
        configure_retriever(persist)
        from ParchiAi.retrieve import _get_collection

        _get_collection("v1.0")
    except (FileNotFoundError, Exception):
        ingest(ROOT / "data" / "policies" / "v1.0", persist_dir=persist, policy_version="v1.0")
        configure_retriever(persist)


def _judge(
    judge_mode: str,
    question: dict[str, Any],
    answer: str,
    rubric: str,
    seed: int,
) -> tuple[dict[str, Any], int, int, str]:
    if judge_mode == "none":
        return {"status": "not_run"}, 0, 0, "n/a"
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
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
        str(getattr(response, "token_source", "estimated")),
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


def evaluate(
    *,
    profile: str,
    limit: int | None = None,
    disables: list[str] | None = None,
    llm_mode: str = "fake",
    judge_mode: str = "fake",
    seed: int = FIXED_SEED,
    allow_modified_eval: bool = False,
    eval_path: Path = EVAL_PATH,
    frozen_path: Path = FROZEN_PATH,
    pricing_path: Path | None = None,
    cache_threshold: float | None = None,
    output_dir: Path | None = None,
    save_output: bool = True,
) -> dict[str, Any]:
    actual_hash, expected_hash, hash_matches = verify_frozen_eval(
        eval_path, frozen_path, allow_modified=allow_modified_eval
    )
    questions = load_questions(eval_path)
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
    stage_totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                 "cost_inr": 0.0, "latency_ms": 0.0, "rows": 0}
    )
    placeholder = bool(pricing.get("_placeholder_pricing") or pricing.get("test_only"))
    cost_reportable = not placeholder and llm_mode in {"live", "replay"}

    # TurnLedger currently relies on sqlite connection finalizers; tolerate an
    # occasional Windows lock during best-effort cleanup of this isolated test DB.
    with tempfile.TemporaryDirectory(
        prefix="parchia-eval-", ignore_cleanup_errors=True
    ) as temporary:
        temp_dir = Path(temporary)
        with _run_environment(
            llm_mode=llm_mode,
            temp_dir=temp_dir,
            seed=seed,
            pricing_path=pricing_path,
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
                kind = question["expected"].get("type", "unknown")
                should_judge = (
                    judge_mode != "none"
                    and kind not in {"out_of_policy", "clarification"}
                    and deterministic["correct"]
                )
                if should_judge:
                    free_text_judge, input_tokens, output_tokens, source = _judge(
                        judge_mode, question, final.answer, rubric, seed
                    )
                    judge_rows += 1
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
                details.append({
                    "id": question["id"],
                    "type": question["expected"].get("type", "unknown"),
                    "turn_count": len(turn_results),
                    "answer": final.answer,
                    "citations": final.citations,
                    "entities": final.entities,
                    "refused": final.refused,
                    "clarification_requested": final.clarification_requested,
                    "cache_hit": any(turn.cache_hit for turn in turn_results),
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
    aggregate = {
        "count": len(details),
        "correct": sum(int(item["deterministic"]["correct"]) for item in details),
        "accuracy": (
            sum(int(item["deterministic"]["correct"]) for item in details) / len(details)
            if details else None
        ),
        "grounded": (
            sum(int(item["deterministic"]["grounded"]) for item in details) / len(details)
            if details else None
        ),
        "by_type": dict(by_type),
    }
    judge_usd, judge_inr = (
        _judge_cost(pricing, judge_tokens_in, judge_tokens_out)
        if judge_mode in {"live", "replay"} else (None, None)
    )
    report = {
        "profile": profile,
        "disable": list(disables or []),
        "cache_similarity": cache_threshold,
        "llm_mode": llm_mode,
        "seed": seed,
        "temperature": 0.0,
        "eval_file": str(Path(eval_path).relative_to(ROOT)) if Path(eval_path).is_relative_to(ROOT) else str(eval_path),
        "eval_sha256": actual_hash,
        "frozen_sha256": expected_hash,
        "eval_frozen": bool(hash_matches),
        "allow_modified_eval": bool(allow_modified_eval and not hash_matches),
        "pricing_reportable": cost_reportable,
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
            "model": JUDGE_MODEL if judge_mode != "none" else None,
            "mode": judge_mode,
            "rows": judge_rows,
            "input_tokens": judge_tokens_in,
            "output_tokens": judge_tokens_out,
            "token_sources": dict(judge_sources),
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
    return report


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=(
        "baseline", "baseline_mid", "baseline_frontier", "optimized",
    ), default="optimized")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--disable", action="append", default=[])
    parser.add_argument("--llm", choices=("fake", "live", "replay"), default="fake")
    parser.add_argument("--judge", choices=("fake", "live", "replay", "none"), default="fake")
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--allow-modified-eval", action="store_true")
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--frozen", type=Path, default=FROZEN_PATH)
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--cache-threshold", type=float)
    args = parser.parse_args(argv)
    try:
        report = evaluate(
            profile=args.profile,
            limit=args.limit,
            disables=args.disable,
            llm_mode=args.llm,
            judge_mode=args.judge,
            seed=args.seed,
            allow_modified_eval=args.allow_modified_eval,
            eval_path=args.eval,
            frozen_path=args.frozen,
            pricing_path=args.pricing,
            cache_threshold=args.cache_threshold,
        )
    except (EvalFreezeError, RuntimeError, ValueError, OSError) as exc:
        print(f"Eval failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Eval completed: {report['aggregate']['count']} questions, "
        f"{report['aggregate']['correct']} deterministic-correct, "
        f"accuracy={report['aggregate']['accuracy']:.1%} "
        f"(out/{Path(report['profile']).name})"
    )
    if report["pricing_notice"]:
        print(report["pricing_notice"])
    print(f"Eval hash: {report['eval_sha256']} (frozen={report['eval_frozen']})")
    print(f"Judge calls: {report['judge']['rows']} (separate ledger: out/judge_cost.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
