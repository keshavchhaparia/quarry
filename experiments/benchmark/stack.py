"""The service under test: its own Postgres and Redis in Docker, one API and one worker process.

Nothing here touches another database: the containers have their own names, ports and volume, and
the processes start in an empty folder so no .env file is read.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import psycopg

from public_data import CACHE

# The checkout whose `quarry` package is run. Point it at another worktree to measure older code.
REPO = Path(os.environ.get("QUARRY_BENCH_CODE", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))
PG_PORT, REDIS_PORT, API_PORT, WORKER_PORT = 55481, 56481, 18481, 18482
DATABASE_URL = f"postgresql://postgres:local@127.0.0.1:{PG_PORT}/quarry"
API = f"http://127.0.0.1:{API_PORT}"
TOKEN = "benchmark"
THREADS = os.environ.get("QUARRY_TORCH_THREADS", "4")
WORKER_DEVICE = os.environ.get("QUARRY_BENCH_INDEX_DEVICE", "cpu")
CONTAINERS = {
    "quarry-bench-pg": ["--memory", "3g", "--shm-size", "1g", "-e", "POSTGRES_PASSWORD=local",
                        "-e", "POSTGRES_DB=quarry", "-v", "quarry-bench-pg:/var/lib/postgresql/data",
                        "-p", f"127.0.0.1:{PG_PORT}:5432", "pgvector/pgvector:pg17",
                        "-c", "shared_buffers=1GB"],
    "quarry-bench-redis": ["-p", f"127.0.0.1:{REDIS_PORT}:6379", "redis:7-alpine"],
}


def _docker(*args, check=True):
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True).stdout.strip()


def _wait(what, ready, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if ready():
                return
        except (httpx.HTTPError, psycopg.Error):
            pass
        time.sleep(1)
    raise TimeoutError(what)


def start_containers():
    running = _docker("ps", "--format", "{{.Names}}").splitlines()
    existing = _docker("ps", "-a", "--format", "{{.Names}}").splitlines()
    for name, args in CONTAINERS.items():
        if name in running:
            continue
        _docker(*(["start", name] if name in existing else ["run", "-d", "--name", name, *args]))
    _wait("postgres", lambda: psycopg.connect(DATABASE_URL, connect_timeout=2).close() is None)


def stop_containers(delete_data=False):
    for name in CONTAINERS:
        _docker("stop", name, check=False)
        if delete_data:
            _docker("rm", name, check=False)
    if delete_data:
        _docker("volume", "rm", "quarry-bench-pg", check=False)


def _environment(extra):
    return {**os.environ, "PYTHONPATH": f"{REPO}:{Path(__file__).parent}", "QUARRY_ENV": "local",
            "QUARRY_DATABASE_URL": DATABASE_URL, "QUARRY_REDIS_URL": f"redis://127.0.0.1:{REDIS_PORT}/0",
            "QUARRY_STORAGE_BACKEND": "postgres", "QUARRY_API_TOKENS": TOKEN, "QUARRY_LOG_LEVEL": "WARNING",
            "QUARRY_TORCH_THREADS": THREADS, "OMP_NUM_THREADS": THREADS, "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1", **extra}


@contextmanager
def service(api_env: dict | None = None):
    """The API and the worker, running this checkout's code. Yields an HTTP client."""
    start_containers()
    folder = CACHE / "run"
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "quarry.cli", "migrate"], check=True, cwd=folder,
                   env=_environment({}), stdout=subprocess.DEVNULL)
    commands = {
        "api": ([sys.executable, "-m", "uvicorn", "quarry.api.app:app", "--port", str(API_PORT),
                 "--log-level", "warning"], api_env or {}),
        "worker": ([sys.executable, str(Path(__file__).parent / "worker.py")],
                   {"PORT": str(WORKER_PORT), "QUARRY_EMBED_DEVICE": WORKER_DEVICE}),
    }
    processes = []
    try:
        for name, (command, extra) in commands.items():
            log = (folder / f"{name}.log").open("w")
            processes.append(subprocess.Popen(["nice", "-n", "15", *command] if name == "worker" else command,
                                              cwd=folder, env=_environment(extra), stdout=log, stderr=log))
        with httpx.Client(base_url=API, timeout=600, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
            _wait("api", lambda: client.get("/health").status_code == 200)
            yield client
    finally:
        for p in processes:
            p.terminate()
        for p in processes:
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
