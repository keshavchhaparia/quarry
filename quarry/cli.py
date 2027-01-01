"""Operational entrypoints: migrate, serve, worker."""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

from .config import settings
from .db import autocommit, conn


def migrate() -> None:
    """Bring the database up to date. The API and the worker both run this at every start.

    One at a time: two at once took the same locks in a different order, and Postgres ended one of them.
    And each file once: a repeated ALTER TABLE changes nothing, but it waits for running builds, and
    every search then waits behind it.
    """
    files = sorted((pathlib.Path(__file__).parent.parent / "migrations").glob("*.sql"))
    if not files:
        print("no migrations found"); return
    with autocommit() as lock:
        lock.execute("SELECT pg_advisory_lock(hashtext('quarry:migrate'))")     # until this connection closes
        for f in files:
            _apply(f)
        from .ingest.pipeline import backfill_keywords
        print(f"{backfill_keywords()} keyword table(s) filled for existing indexes")
    print(f"schema '{settings().db_schema}' is up to date")


def _apply(file: pathlib.Path) -> None:
    """Run a migration unless this exact text ran before. An edited file runs again."""
    sql = file.read_text()
    sha256 = hashlib.sha256(sql.encode()).hexdigest()
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT to_regclass('quarry.migrations') IS NOT NULL AS known")
        if cur.fetchone()["known"]:
            cur.execute("SELECT 1 FROM quarry.migrations WHERE name = %s AND sha256 = %s", (file.name, sha256))
            if cur.fetchone():
                return
        print(f"applying {file.name} ...", end=" ", flush=True)
        cur.execute(sql)
        cur.execute("CREATE TABLE IF NOT EXISTS quarry.migrations (name text PRIMARY KEY, sha256 text NOT NULL, "
                    "applied_at timestamptz NOT NULL DEFAULT now())")
        cur.execute("INSERT INTO quarry.migrations (name, sha256) VALUES (%s, %s) ON CONFLICT (name) "
                    "DO UPDATE SET sha256 = excluded.sha256, applied_at = now()", (file.name, sha256))
        c.commit()
    print("ok")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "migrate":
        migrate()
    elif cmd == "serve":
        subprocess.run([sys.executable, "-m", "uvicorn", "quarry.api.app:app",
                        "--host", "0.0.0.0", "--port", "8080", *sys.argv[2:]], check=False)
    elif cmd == "worker":
        from .ingest.worker import run
        run()
    else:
        print("usage: python -m quarry.cli [migrate|serve|worker]")


if __name__ == "__main__":
    main()
