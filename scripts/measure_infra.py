"""Load-test the HTTP API and record measured infrastructure capacity.

Allocation formulas quoted for reports:
    infra_alloc_usd_per_query = host_hourly_usd / measured_queries_per_hour
    ingestion_alloc_usd_per_query = ingestion_usd_total / assumed_corpus_queries_lifetime

Measurements from STAGES=fake or a test-only tariff are diagnostics, not
reportable product throughput, and are never written into pricing.yaml.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ParchiAi.config import PRICING_PATH, load_pricing

DEFAULT_EVAL = ROOT / "data" / "eval" / "questions.jsonl"
DEFAULT_OUTPUT = ROOT / "out" / "infra_measured.json"
CONCURRENCIES = (1, 4, 8)


def _load_questions(path: Path) -> list[dict[str, Any]]:
    questions = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        questions.append(json.loads(line))
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(process: subprocess.Popen, base_url: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"API exited during startup with code {process.returncode}")
        try:
            response = httpx.get(f"{base_url}/health", timeout=0.5)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"API did not become ready at {base_url}")


@contextmanager
def _managed_fake_api():
    temporary = tempfile.TemporaryDirectory(prefix="parchia-measure-")
    temp_path = Path(temporary.name)
    port = _port()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]
    )
    env.update({
        "PARCHIAI_API_HOST": "127.0.0.1",
        "PARCHIAI_API_PORT": str(port),
        "PARCHIAI_SESSION_DB": str(temp_path / "sessions.sqlite"),
        "PARCHIAI_LEDGER_DB": str(temp_path / "ledger.sqlite"),
        "PARCHIAI_CACHE_DB": str(temp_path / "cache.sqlite"),
        "PARCHIAI_CACHE_BACKEND": "sqlite",
        "PARCHIAI_PRICING_PATH": str(ROOT / "tests" / "b_pricing_fixture.yaml"),
        "ALLOW_PLACEHOLDER_PRICING": "1",
        "STAGES": "fake",
        "PROFILE": "optimized",
    })
    env.pop("OFFLINE", None)
    env.pop("REPLAY", None)
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ParchiAi.api:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(process, base_url)
        yield base_url, process.pid
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        temporary.cleanup()


class _ResourceSampler:
    def __init__(self, target_pid: int | None):
        try:
            import psutil
        except ImportError:
            psutil = None
        self.psutil = psutil
        self.target = None
        if psutil is not None and target_pid:
            try:
                self.target = psutil.Process(target_pid)
            except psutil.Error:
                self.target = None
        self.stop_event = threading.Event()
        self.thread = None
        self.samples: list[dict[str, float]] = []

    def start(self):
        if self.psutil is None:
            return

        def sample():
            psutil = self.psutil
            while not self.stop_event.is_set():
                item = {
                    "system_cpu_percent": float(psutil.cpu_percent(interval=0.2)),
                    "system_memory_percent": float(psutil.virtual_memory().percent),
                    "system_memory_used_bytes": float(psutil.virtual_memory().used),
                }
                if self.target is not None:
                    try:
                        item["api_process_cpu_percent"] = float(self.target.cpu_percent(interval=None))
                        item["api_process_rss_bytes"] = float(self.target.memory_info().rss)
                    except psutil.Error:
                        pass
                self.samples.append(item)

        self.thread = threading.Thread(target=sample, name="infra-resource-sampler", daemon=True)
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        if not self.samples:
            return {
                "resource_sampler": "psutil unavailable",
                "system_cpu_percent_avg": None,
                "system_cpu_percent_peak": None,
                "system_memory_used_bytes_peak": None,
                "api_process_cpu_percent_avg": None,
                "api_process_rss_bytes_peak": None,
            }
        def avg(key):
            values = [sample[key] for sample in self.samples if key in sample]
            return sum(values) / len(values) if values else None
        def peak(key):
            values = [sample[key] for sample in self.samples if key in sample]
            return max(values) if values else None
        return {
            "resource_sampler": "psutil",
            "system_cpu_percent_avg": avg("system_cpu_percent"),
            "system_cpu_percent_peak": peak("system_cpu_percent"),
            "system_memory_percent_avg": avg("system_memory_percent"),
            "system_memory_used_bytes_peak": peak("system_memory_used_bytes"),
            "api_process_cpu_percent_avg": avg("api_process_cpu_percent"),
            "api_process_rss_bytes_peak": peak("api_process_rss_bytes"),
            "resource_samples": len(self.samples),
        }


async def _run_batch(
    base_url: str,
    questions: list[dict[str, Any]],
    count: int,
    concurrency: int,
    timeout: float,
    target_pid: int | None,
) -> dict[str, Any]:
    limiter = asyncio.Semaphore(concurrency)
    run_id = uuid.uuid4().hex[:10]
    samples: list[dict[str, Any]] = []
    sampler = _ResourceSampler(target_pid)
    sampler.start()
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def one(index: int):
            question = questions[index % len(questions)]
            turns = question.get("turns") or [""]
            message = str(turns[0])
            profile_data = question.get("profile") or {}
            profile = "baseline" if index % 2 == 0 else "optimized"
            payload = {
                "session_id": f"infra-{run_id}-{concurrency}-{index}",
                "message": message,
                "grade": str(profile_data.get("grade", "L3")),
                "home_city": str(profile_data.get("home_city", "Bengaluru")),
                "profile": profile,
            }
            started = time.perf_counter()
            async with limiter:
                try:
                    response = await client.post(f"{base_url}/chat", json=payload)
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    samples.append({
                        "index": index,
                        "profile": profile,
                        "status": response.status_code,
                        "latency_ms": elapsed_ms,
                        "error": None if response.is_success else f"http_{response.status_code}",
                    })
                except Exception as error:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    samples.append({
                        "index": index,
                        "profile": profile,
                        "status": None,
                        "latency_ms": elapsed_ms,
                        "error": type(error).__name__,
                    })

        await asyncio.gather(*(one(index) for index in range(count)))
    elapsed_s = time.perf_counter() - start
    resources = sampler.stop()
    successes = [sample for sample in samples if sample["status"] and 200 <= sample["status"] < 300]
    latencies = sorted(sample["latency_ms"] for sample in successes)

    def percentile(values: list[float], percent: float):
        if not values:
            return None
        index = max(0, min(len(values) - 1, int(round((percent / 100) * (len(values) - 1)))))
        return values[index]

    by_profile = {}
    for profile in ("baseline", "optimized"):
        profile_samples = [
            sample for sample in successes if sample["profile"] == profile
        ]
        by_profile[profile] = {
            "successful_queries": len(profile_samples),
            "queries_per_hour": (
                len(profile_samples) / elapsed_s * 3600 if elapsed_s > 0 else None
            ),
        }
    return {
        "concurrency": concurrency,
        "requested_queries": count,
        "successful_queries": len(successes),
        "failed_queries": count - len(successes),
        "elapsed_seconds": elapsed_s,
        "queries_per_hour": len(successes) / elapsed_s * 3600 if elapsed_s > 0 else None,
        "profile_throughput": by_profile,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "first_request_latency_ms": next(
            (sample["latency_ms"] for sample in samples if sample["index"] == 0), None
        ),
        **resources,
        "errors": [
            {"index": sample["index"], "status": sample["status"], "error": sample["error"]}
            for sample in samples if sample["error"]
        ][:20],
    }


def _update_measured_qph(path: Path, value: float) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    infra_index = next((i for i, line in enumerate(lines) if line.strip() == "infra:"), None)
    if infra_index is None:
        raise ValueError(f"pricing file has no infra section: {path}")
    end = len(lines)
    for i in range(infra_index + 1, len(lines)):
        if lines[i] and not lines[i][0].isspace() and not lines[i].lstrip().startswith("#"):
            end = i
            break
    key_index = next(
        (i for i in range(infra_index + 1, end)
         if lines[i].lstrip().startswith("measured_queries_per_hour:")),
        None,
    )
    if key_index is None:
        raise ValueError(f"pricing file has no infra.measured_queries_per_hour: {path}")
    prefix = lines[key_index].split("measured_queries_per_hour:", 1)[0]
    comment = ""
    if "#" in lines[key_index]:
        comment = "  #" + lines[key_index].split("#", 1)[1]
    lines[key_index] = f"{prefix}measured_queries_per_hour: {value:.3f}{comment}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("PARCHIAI_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--eval", dest="eval_path", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--queries", type=int, default=200,
                        help="number of mixed requests at each concurrency level")
    parser.add_argument("--concurrency", type=int, nargs="+", default=list(CONCURRENCIES))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pricing", type=Path, default=PRICING_PATH)
    parser.add_argument("--api-pid", type=int)
    parser.add_argument("--start-api", action="store_true",
                        help="start an isolated STAGES=fake API using the test-only tariff")
    parser.add_argument("--write-config", action="store_true",
                        help="write measured throughput to pricing.yaml (real runs only)")
    args = parser.parse_args(argv)
    if args.queries != 200:
        parser.error("R3 measurement contract requires exactly 200 requests per concurrency level")
    if sorted(set(args.concurrency)) != list(CONCURRENCIES):
        parser.error("concurrency levels must be exactly 1, 4, and 8")
    try:
        questions = _load_questions(args.eval_path)
        pricing_source = (
            ROOT / "tests" / "b_pricing_fixture.yaml" if args.start_api else args.pricing
        )
        pricing = load_pricing(pricing_source, enforce=False)
        mode = "fake" if args.start_api else os.getenv("STAGES", "real").casefold()
        if args.start_api:
            with _managed_fake_api() as (base_url, target_pid):
                health_response = httpx.get(f"{base_url}/health", timeout=5)
                health_response.raise_for_status()
                health = health_response.json()
                measurements = [
                    asyncio.run(_run_batch(base_url, questions, 200, concurrency,
                                           args.timeout, target_pid))
                    for concurrency in CONCURRENCIES
                ]
        else:
            health_response = httpx.get(f"{args.base_url.rstrip('/')}/health", timeout=5)
            health_response.raise_for_status()
            health = health_response.json()
            api_mode = str(health.get("stages", mode)).casefold()
            if api_mode in {"fake", "real"}:
                mode = api_mode
            measurements = [
                asyncio.run(_run_batch(args.base_url, questions, 200, concurrency,
                                       args.timeout, args.api_pid))
                for concurrency in CONCURRENCIES
            ]
            base_url = args.base_url
    except Exception as error:
        if not args.start_api and isinstance(error, httpx.RequestError):
            print(
                f"Infrastructure measurement failed: API unavailable at {args.base_url}. "
                "Start it in another terminal with `mingw32-make run`; "
                "for a test-only load use `python scripts/measure_infra.py --start-api`.",
                file=sys.stderr,
            )
        else:
            print(
                f"Infrastructure measurement failed: {type(error).__name__}: {error}",
                file=sys.stderr,
            )
        return 1

    successful = all(item["failed_queries"] == 0 for item in measurements)
    test_only_tariff = bool(pricing.get("test_only"))
    placeholder = bool(pricing.get("_placeholder_pricing"))
    api_placeholder = bool(health.get("placeholder_pricing"))
    reportable = (
        mode == "real" and not test_only_tariff and not placeholder
        and not api_placeholder and successful
    )
    best_throughput = max(
        (item["queries_per_hour"] for item in measurements if item["queries_per_hour"] is not None),
        default=None,
    )
    result = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "measurement_mode": mode,
        "reportable": reportable,
        "test_only_pricing": test_only_tariff,
        "pricing_placeholder": placeholder,
        "api_placeholder_pricing": api_placeholder,
        "api_reported_stages": health.get("stages"),
        "eval_question_count": len(questions),
        "eval_set_frozen": (ROOT / "data" / "eval" / "FROZEN.sha256").exists(),
        "queries_per_concurrency": 200,
        "recommended_queries_per_hour": best_throughput,
        "config_updated": False,
        "recommended_source_concurrency": max(
            measurements, key=lambda item: item["queries_per_hour"] or 0
        )["concurrency"],
        "measurements": {str(item["concurrency"]): item for item in measurements},
        "assumptions": [
            "Each request creates an isolated session.",
            "Profiles alternate baseline/optimized; questions cycle through the current eval file.",
            "CPU and memory are sampled during each load batch; API process metrics are included when available.",
            "STAGES=fake and test-only pricing measurements are diagnostics only.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for item in measurements:
        print(
            f"concurrency={item['concurrency']} success={item['successful_queries']}/200 "
            f"qph={item['queries_per_hour']:.2f} "
            f"p50={item['p50_latency_ms']:.2f}ms p95={item['p95_latency_ms']:.2f}ms"
            if item["queries_per_hour"] is not None else
            f"concurrency={item['concurrency']} success={item['successful_queries']}/200 qph=TBD"
        )
    print(f"CPU/memory metrics: {measurements[-1]['resource_sampler']}")
    print(f"Measurement status: {'REPORTABLE' if reportable else 'TEST/PLACEHOLDER — NOT REPORTABLE'}")
    print(f"Wrote {args.output}")

    if args.write_config:
        if mode != "real" or test_only_tariff or not successful or best_throughput is None:
            print(
                "--write-config refused: only a complete STAGES=real run using "
                "non-test pricing can update measured throughput.",
                file=sys.stderr,
            )
            return 2
        try:
            _update_measured_qph(args.pricing, best_throughput)
        except (OSError, ValueError) as error:
            print(f"Config update failed: {error}", file=sys.stderr)
            return 2
        result["config_updated"] = True
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Updated infra.measured_queries_per_hour in {args.pricing}")
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
