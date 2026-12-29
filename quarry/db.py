"""Database access. Sync psycopg throughout — the hot query is ~2ms, so an async driver
buys nothing and costs complexity. FastAPI runs these in a threadpool."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings

log = logging.getLogger("quarry.db")

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    """A POOL, not per-request connections. Cold connect measured 32ms internal and
    571ms external — a connection per query would dominate the entire pipeline.

    `check` validates a connection before handing it out, and `max_lifetime` recycles
    them. Without these, a pooled connection that died while idle (proxy restart,
    failover, idle timeout) is handed to a request and fails with "server closed the
    connection unexpectedly". That is not hypothetical: it took down both the API and the
    worker against a proxied database.
    """
    global _pool
    if _pool is None:
        cfg = settings()
        _pool = ConnectionPool(
            cfg.database_url,
            min_size=1,
            max_size=cfg.db_pool_size,
            max_lifetime=300,            # recycle before an upstream idle-timeout bites
            max_idle=60,
            timeout=30,
            check=ConnectionPool.check_connection,
            kwargs={
                "row_factory": dict_row,
                # The hnsw settings matter only to an index large enough to have an ANN index:
                # how wide to search, and to keep searching until enough rows are found.
                "options": (f"-c search_path={cfg.db_schema},public "
                            f"-c hnsw.ef_search={cfg.ann_ef_search} "
                            "-c hnsw.iterative_scan=strict_order"),
                "connect_timeout": 15,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
            open=True,
        )
    return _pool


def _is_transient(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)) and any(
        m in text for m in ("server closed", "connection", "timeout", "terminating", "eof"))


@contextmanager
def conn(retries: int = 2) -> Iterator[Connection]:
    """Yield a pooled connection, retrying once on a transient connection failure.

    Only the connection acquisition is retried — the caller's work is NOT replayed, so a
    statement that already ran is never run twice.
    """
    last: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            with pool().connection() as c:
                yield c
            return
        except Exception as exc:                      # noqa: BLE001
            if not _is_transient(exc) or attempt == retries:
                raise
            last = exc
            log.warning("transient db error (attempt %d/%d): %s",
                        attempt + 1, retries + 1, str(exc)[:160])
            time.sleep(0.5 * (attempt + 1))
    if last:
        raise last


def autocommit() -> Connection:
    """A connection of its own, outside any transaction, for statements that need that
    (CREATE INDEX CONCURRENTLY). Use it as a context manager; it closes at the end."""
    cfg = settings()
    return psycopg.connect(cfg.database_url, autocommit=True,
                           options=f"-c search_path={cfg.db_schema},public")


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
