"""OWNER: B — start local FastAPI and Streamlit processes together."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (src_path, str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    api_host = env.get("PARCHIAI_API_HOST", "127.0.0.1")
    api_port = env.get("PARCHIAI_API_PORT", "8000")
    api = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "ParchiAi.api:app",
            "--host", api_host, "--port", api_port,
        ],
        cwd=ROOT,
        env=env,
    )
    ui = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=ROOT,
        env=env,
    )
    print(f"API: http://{api_host}:{api_port}  UI: http://localhost:8501", flush=True)
    try:
        while api.poll() is None and ui.poll() is None:
            time.sleep(0.5)
        return int(api.returncode or ui.returncode or 0)
    except KeyboardInterrupt:
        return 0
    finally:
        for process in (ui, api):
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        for process in (ui, api):
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
