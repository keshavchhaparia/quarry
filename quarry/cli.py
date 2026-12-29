"""Operational entrypoints: migrate, serve, worker."""
from __future__ import annotations

import pathlib
import subprocess
import sys

from .config import settings
from .db import conn


def migrate() -> None:
    root = pathlib.Path(__file__).parent.parent / "migrations"
    files = sorted(root.glob("*.sql"))
    if not files:
        print("no migrations found"); return
    for f in files:
        print(f"applying {f.name} ...", end=" ", flush=True)
        with conn() as c, c.cursor() as cur:
            cur.execute(f.read_text())
            c.commit()
        print("ok")
    from .ingest.pipeline import backfill_keyword_postings
    print(f"keyword scores added to {backfill_keyword_postings()} existing index(es)")
    print(f"schema '{settings().db_schema}' is up to date")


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
