"""ingest-worker: the throughput deployment. Parses, chunks and bulk-embeds.

Separate from query-api on purpose. Scale this on queue depth, not request rate.
Multi-worker safe: Redis BRPOPLPUSH + exclusive lease hands each job to exactly one worker.
The API never calls reserve()/reclaim() — this process is the sole queue consumer.
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import time

from ..adapters import chunkers, embedders, parsers  # noqa: F401  (registers adapters)
from ..adapters.base import CHUNKERS, EMBEDDERS
from ..config import settings
from ..db import close_pool, conn
from . import queue
from .pipeline import PIPELINE_VERSION, build_index, parse_document

log = logging.getLogger("quarry.worker")
_running = True

# Cached embedder readiness (30–60s).
_embedder_probe: dict = {"ok": None, "checked_at": 0.0, "error": None}


def _stop(signum, frame):        # noqa: ANN001, ARG001
    global _running
    log.info("shutdown requested, finishing current job")
    _running = False


def _db_ok() -> tuple[bool, str | None]:
    try:
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]


def _redis_ok() -> tuple[bool, str | None]:
    try:
        return (True, None) if queue.ping() else (False, "ping returned false")
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]


def _embedder_ok(force: bool = False) -> tuple[bool, str | None]:
    """Worker needs the default embedder to build indexes — probe and cache 30–60s."""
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
        name = cfg.default_embedder
        if name not in EMBEDDERS:
            ok, err = False, f"embedder '{name}' not registered"
        else:
            EMBEDDERS.create(name)  # construct; fails if deps/config missing
            ok, err = True, None
    except Exception as exc:  # noqa: BLE001
        ok, err = False, str(exc)[:200]
    _embedder_probe.update(ok=ok, checked_at=now, error=err)
    return ok, err


def _readiness() -> tuple[bool, dict]:
    db_ok, db_err = _db_ok()
    redis_ok, redis_err = _redis_ok()
    emb_ok, emb_err = _embedder_ok()
    ready = db_ok and redis_ok and emb_ok and _running
    body = {
        "status": "ok" if ready else ("draining" if not _running else "unavailable"),
        "role": "worker",
        "database": db_ok,
        "redis": redis_ok,
        "embedder": emb_ok,
        "queue_depth": -1,
        "error": db_err or redis_err or emb_err,
        "pipeline_version": PIPELINE_VERSION,
    }
    try:
        body["queue_depth"] = queue.depth()
    except Exception:  # noqa: BLE001
        pass
    try:
        import resource
        body["peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024))
    except Exception:  # noqa: BLE001
        body["peak_rss_mb"] = None
    return ready, body


def _serve_health(port: int = 8080) -> None:
    """Serve GET /live, /ready, /health from a daemon thread.

    /live  — always 200 while the process is up (liveness).
    /ready — non-2xx when Redis/DB/embedder required for this role are down.
    /health — same as /ready so Railway's healthcheckPath keeps failing correctly.
    """
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):                                      # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/live":
                body = _json.dumps({"status": "alive", "role": "worker"}).encode()
                code = 200
            elif path in ("/ready", "/health", "/"):
                ready, payload = _readiness()
                body = _json.dumps(payload).encode()
                code = 200 if ready else 503
            else:
                body = b'{"error":"not found"}'
                code = 404
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):                             # noqa: ANN002, ARG002
            pass

    try:
        srv = HTTPServer(("0.0.0.0", port), H)
    except OSError as exc:
        log.warning("worker health server could not bind :%d (%s) — continuing", port, exc)
        return
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("worker health endpoints on :%d{/live,/ready,/health}", port)


HANDLERS = {
    "parse_document": lambda p: parse_document(p["document_id"], p.get("parser")),
    "build_index": lambda p: build_index(p["index_id"]),
}


def _post_build(payload: dict) -> None:
    """Activate the index if the caller asked for it and the build succeeded."""
    if not payload.get("activate_when_ready"):
        return
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT collection_id, status FROM indexes WHERE id=%s",
                    (payload["index_id"],))
        row = cur.fetchone()
        if row and row["status"] == "ready":
            cur.execute("UPDATE collections SET active_index_id=%s, updated_at=now() WHERE id=%s",
                        (payload["index_id"], row["collection_id"]))
            c.commit()
            log.info("activated index %s", payload["index_id"])


def run() -> None:
    cfg = settings()
    logging.basicConfig(level=cfg.log_level,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg.validate_for_boot(role="worker")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info(
        "ingest-worker up; queue=%s depth=%d pipeline_version=%d chunkers=%s embedders=%s",
        cfg.queue_name, queue.depth(), PIPELINE_VERSION,
        CHUNKERS.names(), EMBEDDERS.names())
    port = int(os.environ.get("PORT", "8080"))
    _serve_health(port)

    while _running:
        job = queue.reserve(timeout=5)
        if job is None:
            continue
        kind, payload, job_id = job["kind"], job["payload"], str(job["id"])
        lease_token = job.get("lease_token")
        attempts = int(job.get("attempts") or 1)
        handler = HANDLERS.get(kind)
        if handler is None:
            queue.complete(job_id, error=f"unknown job kind '{kind}'", lease_token=lease_token)
            continue
        t0 = time.perf_counter()
        try:
            result = handler(payload)
            if kind == "build_index":
                _post_build(payload)
            if queue.complete(job_id, lease_token=lease_token):
                log.info("%s ok in %.1fs %s", kind, time.perf_counter() - t0, result)
        except Exception as exc:              # noqa: BLE001
            log.exception("%s failed", kind)
            outcome = queue.fail_or_retry(
                job_id, error=str(exc)[:2000], attempts=attempts, lease_token=lease_token)
            log.info("%s %s after attempt=%d", kind, outcome, attempts)

    close_pool()
    log.info("ingest-worker stopped")


if __name__ == "__main__":
    run()
    sys.exit(0)
