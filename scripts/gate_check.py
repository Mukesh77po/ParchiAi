"""OWNER: B — exercise the five-turn RAG story through a restartable API server."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_server(env: dict[str, str], port: int):
    return subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "ParchiAi.api:app",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _wait_for_server(process, url: str) -> bool:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            response = httpx.get(f"{url}/health", timeout=0.5)
            if response.status_code == 200:
                return True
        except httpx.HTTPError:
            time.sleep(0.2)
    return False


def _stop_server(process) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def _post(url: str, path: str, payload: dict) -> dict:
    response = httpx.post(f"{url}{path}", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def _check(name: str, condition: bool, details: str = "") -> bool:
    print(f"{'PASS' if condition else 'FAIL'} {name}" + (f": {details}" if details else ""))
    return condition


def _runtime_env(mode: str, temp_dir: Path, port: int) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    env["PARCHIAI_API_HOST"] = "127.0.0.1"
    env["PARCHIAI_API_PORT"] = str(port)
    env["PARCHIAI_SESSION_DB"] = str(temp_dir / "sessions.sqlite")
    env["PARCHIAI_LEDGER_DB"] = str(temp_dir / "ledger.sqlite")
    env["PARCHIAI_CACHE_DB"] = str(temp_dir / "cache.sqlite")
    env["PARCHIAI_CACHE_BACKEND"] = "sqlite"
    env["ALLOW_PLACEHOLDER_PRICING"] = "1"
    if mode == "fake":
        # A test-only tariff proves the accounting path emits positive ledger
        # costs. This fixture is not for product reports or deck claims.
        env["PARCHIAI_PRICING_PATH"] = str(ROOT / "tests" / "b_pricing_fixture.yaml")
        env["STAGES"] = "fake"
        env.pop("OFFLINE", None)
        env.pop("REPLAY", None)
    else:
        env.pop("PARCHIAI_PRICING_PATH", None)
        env["STAGES"] = "real"
        if mode == "replay":
            env["REPLAY"] = "1"
            env["OFFLINE"] = "1"
        else:
            env.pop("REPLAY", None)
            env.pop("OFFLINE", None)
    return env


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=("fake", "live", "replay"), default="fake")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "out" / "gate_check.json",
        help="write the result here instead of replacing out/gate_check.json",
    )
    args = parser.parse_args()
    outcomes: list[bool] = []
    with tempfile.TemporaryDirectory(prefix="parchia-gate-") as temporary:
        temp_dir = Path(temporary)
        port = _port()
        url = f"http://127.0.0.1:{port}"
        env = _runtime_env(args.llm, temp_dir, port)
        session_id = str(uuid.uuid4())
        server = _start_server(env, port)
        try:
            ready = _wait_for_server(server, url)
            outcomes.append(_check("API starts with pricing guard", ready))
            if not ready:
                return 1
            payload_base = {
                "session_id": session_id,
                "grade": "L3",
                "home_city": "Bengaluru",
                "profile": "optimized",
            }

            first = _post(
                url, "/chat",
                {**payload_base, "message": "I’m L3, travelling to Mumbai for 3 nights"},
            )
            outcomes.append(_check(
                "1. context stored",
                first.get("entities", {}).get("city") == "Mumbai"
                and first.get("entities", {}).get("grade") == "L3",
                "Mumbai / L3 / 3 nights",
            ))

            hotel = _post(
                url, "/chat",
                {**payload_base, "message": "What is the hotel cap for an L3 in Mumbai?"},
            )
            outcomes.append(_check(
                "2. hotel cap grounded",
                "₹7,000" in hotel.get("answer", "")
                and "[03_accommodation.md §3.2]" in hotel.get("answer", ""),
                hotel.get("answer", ""),
            ))

            meals = _post(
                url, "/chat",
                {**payload_base, "message": "And meals?"},
            )
            outcomes.append(_check(
                "3. meal follow-up carries entities",
                meals.get("entities", {}).get("city") == "Mumbai"
                and meals.get("entities", {}).get("grade") == "L3"
                and "₹1,600" in meals.get("answer", ""),
                meals.get("answer", ""),
            ))

            weekend = _post(
                url, "/chat",
                {**payload_base, "message": "Can I stay an extra night for the weekend?"},
            )
            weekend_answer = weekend.get("answer", "").casefold()
            outcomes.append(_check(
                "4. weekend condition",
                "lowers the total airfare" in weekend_answer
                and "manager approval" in weekend_answer
                and "yes, you can" not in weekend_answer,
                weekend.get("answer", ""),
            ))

            pet = _post(
                url, "/chat",
                {**payload_base, "message": "What about pet travel?"},
            )
            outcomes.append(_check(
                "5. pet travel refused",
                pet.get("refused") is True
                and "Not covered in the current policy (v1.0)" in pet.get("answer", "")
                and "[02_travel.md §2.1]" in pet.get("answer", ""),
                pet.get("answer", ""),
            ))

            _stop_server(server)
            server = _start_server(env, port)
            restarted = _wait_for_server(server, url)
            followup = (
                _post(url, "/chat", {**payload_base, "message": "And meals?"})
                if restarted else {}
            )
            outcomes.append(_check(
                "restart survives stored context",
                restarted
                and followup.get("entities", {}).get("city") == "Mumbai"
                and followup.get("entities", {}).get("grade") == "L3",
                "Mumbai / L3 after server restart",
            ))
        except Exception as exc:
            outcomes.append(_check("story request completed", False, type(exc).__name__))
        finally:
            _stop_server(server)

        ledger_path = temp_dir / "ledger.sqlite"
        try:
            with closing(sqlite3.connect(ledger_path)) as connection:
                stages = {
                    row[0] for row in connection.execute(
                        "SELECT DISTINCT stage FROM ledger WHERE session_id=? AND shadow=0",
                        (session_id,),
                    )
                }
                cost = connection.execute(
                    """SELECT COALESCE(SUM(cost_usd), 0) FROM ledger
                       WHERE session_id=? AND shadow=0 AND stage <> 'turn_summary'""",
                    (session_id,),
                ).fetchone()[0]
            required = {
                "embed_query", "cache_lookup", "rewrite", "retrieve", "rerank",
                "context_compress", "generate", "verify", "infra_alloc", "ingestion_alloc",
            }
            outcomes.append(_check("non-shadow stage ledger complete", required <= stages))
            outcomes.append(_check(
                "cost greater than zero",
                float(cost) > 0,
                "test-only fixture tariff; not reportable",
            ))
        except sqlite3.Error as exc:
            outcomes.append(_check("ledger assertions", False, type(exc).__name__))

    passed = bool(outcomes) and all(outcomes)
    result = {
        "llm_mode": args.llm,
        "passed": passed,
        "restart_survived": len(outcomes) >= 7 and outcomes[6],
        "test_only": args.llm == "fake",
        "checks_passed": sum(outcomes),
        "checks_total": len(outcomes),
        "cost_usd": "TBD" if args.llm == "fake" else None,
        "cost_reportable": False if args.llm == "fake" else "requires pricing audit",
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Gate result: {sum(outcomes)}/{len(outcomes)} checks passed")
    print(f"Wrote {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
