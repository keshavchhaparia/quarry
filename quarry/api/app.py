"""query-api: the latency-critical deployment. Stateless, holds the query embedder warm,
micro-batches across all callers. Scale this horizontally on request volume.

Never run ingestion here — a bulk embed job saturates every core and would push live
retrieval from ~10ms into the hundreds. The API enqueues jobs; only the worker reserves.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..adapters import chunkers, embedders, parsers  # noqa: F401  (registers adapters)
from ..config import settings
from ..db import close_pool, conn, pool
from ..retrieval import embedder_pool, rerank
from .probe import router as probe_router
from .answer import router as answer_router
from .routes import router

log = logging.getLogger("quarry")

# Cached embedder readiness probe (Needle: 30–60s).
_embedder_probe: dict = {"ok": None, "checked_at": 0.0, "error": None}


def _probe_embedder(force: bool = False) -> tuple[bool, str | None]:
    cfg = settings()
    now = time.monotonic()
    cache_s = max(30, min(60, int(cfg.ready_embedder_cache_s)))
    if (
        not force
        and _embedder_probe["ok"] is not None
        and (now - _embedder_probe["checked_at"]) < cache_s
    ):
        return bool(_embedder_probe["ok"]), _embedder_probe["error"]
    try:
        # sync warm check: pool_for exists; actual encode is async — use dim/lookup
        embedder_pool.pool_for(cfg.default_embedder)
        ok, err = True, None
    except Exception as exc:  # noqa: BLE001
        ok, err = False, str(exc)[:200]
    _embedder_probe.update(ok=ok, checked_at=now, error=err)
    return ok, err


def _db_ok() -> tuple[bool, str | None]:
    try:
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]


def _readiness_payload() -> tuple[int, dict]:
    """Role=api readiness: DB required; embedder required when warm-on-boot is on."""
    cfg = settings()
    db_ok, db_err = _db_ok()
    emb_ok, emb_err = True, None
    if cfg.embed_warm_on_boot:
        emb_ok, emb_err = _probe_embedder()
    ready = db_ok and emb_ok
    body = {
        "status": "ok" if ready else "unavailable",
        "role": "api",
        "database": db_ok,
        "embedder": emb_ok,
        "error": db_err or emb_err,
        "embedder_batching": embedder_pool.stats(),
    }
    return (200 if ready else 503), body


def _embedders_in_use() -> list[str]:
    """The default embedder, then those of active indexes: after the default changes, a question to
    an older index should not wait while its model loads."""
    names = [settings().default_embedder]
    try:
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT DISTINCT i.embedder_name AS name FROM collections c "
                        "JOIN indexes i ON i.id = c.active_index_id")
            names += [row["name"] for row in cur.fetchall()]
    except Exception as exc:                 # noqa: BLE001
        log.warning("could not list the embedders in use: %s", exc)
    return list(dict.fromkeys(names))


async def _warm_embedders() -> None:
    """Readiness depends on the default embedder only; another one failing is logged."""
    for name in _embedders_in_use():
        try:
            await embedder_pool.pool_for(name).warm()
            log.info("warmed embedder %s", name)
            error = None
        except Exception as exc:             # noqa: BLE001
            log.warning("embedder %s warmup failed: %s", name, exc)
            error = str(exc)[:200]
        if name == settings().default_embedder:
            _embedder_probe.update(ok=error is None, checked_at=time.monotonic(), error=error)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = settings()
    logging.basicConfig(level=cfg.log_level)
    cfg.validate_for_boot(role="api")
    pool()                                   # open the connection pool eagerly
    if cfg.embed_warm_on_boot:
        await _warm_embedders()
    if cfg.rerank_warm_on_boot:
        await rerank.warm()
    yield
    close_pool()


app = FastAPI(
    title="Quarry",
    version="0.1.0",
    description="Document ingestion and retrieval. Upload documents, build configurable "
                "indexes over them, retrieve chunks in single-digit milliseconds.",
    lifespan=lifespan,
)
app.include_router(router, prefix="/v1")

# Custom-action KB endpoint for voice-agent platforms, mounted at the ROOT and WITHOUT bearer auth.
#
# This is forced by the integration, not chosen: a platform custom action may send
# `"headers": {}`, with no way to attach an Authorization header. The options were an
# unauthenticated path, or a secret in the URL (which the platform CAN carry as a query param).
#
# Defence in depth instead of a bearer token:
#   * kb_id is an unguessable UUID and is REQUIRED — no kb_id, no answer
#   * set QUARRY_ANSWER_TOKEN to require ?t=<token> on the URL (REQUIRED outside local)
#   * the endpoint is read-only: it cannot create, mutate or delete anything
app.include_router(answer_router)
app.include_router(probe_router)


@app.get("/live")
def live():
    """Liveness: process is up. Always 200 if we can answer. No dependency checks."""
    return {"status": "alive", "role": "api"}


@app.get("/ready")
def ready():
    """Readiness: role-required deps. Non-2xx when DB (or required embedder) is down."""
    code, body = _readiness_payload()
    return JSONResponse(status_code=code, content=body)


@app.get("/health")
def health():
    """Platform healthcheck target (= readiness). Non-2xx when role-required deps are down.

    Prefer /live for liveness probes and /ready for readiness; /health stays as readiness
    so existing Railway healthcheckPath keeps the correct failure signal.
    """
    code, body = _readiness_payload()
    return JSONResponse(status_code=code, content=body)
