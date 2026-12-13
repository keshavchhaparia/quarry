"""Redis-backed job queue with a durable Postgres audit trail.

Redis carries the QUEUE (fast, blocking pop, multi-worker safe). Postgres carries the
JOB RECORD (what clients poll, and what survives a Redis flush). Losing Redis loses
scheduling, never history.

Reliability:
  * BRPOPLPUSH moves the id onto a per-worker processing list.
  * An exclusive lease (Redis hash + fence token) is granted on reserve. complete() /
    fail_or_retry() only succeed when the caller's fence token still owns the lease —
    so a reclaimed job cannot be double-completed by a late original worker.
  * reclaim() atomically steals expired leases (Lua CAS) and re-queues. Handlers are
    already idempotent on PIPELINE_VERSION / config_hash, so a reclaimed parse/build
    is safe to re-run.
"""
from __future__ import annotations

import json
import logging
import socket
import time
import uuid

import redis

from ..config import settings
from ..db import conn

log = logging.getLogger("quarry.queue")

_redis: redis.Redis | None = None

BLOCK_TIMEOUT = 5          # seconds a worker blocks waiting for a job

# Atomic: if lease still expired for this job+token, delete lease and return 1.
_RECLAIM_LUA = """
local lease_key = KEYS[1]
local inflight_key = KEYS[2]
local job_id = ARGV[1]
local now = tonumber(ARGV[2])
local raw = redis.call('HGET', lease_key, job_id)
if not raw then
  redis.call('ZREM', inflight_key, job_id)
  return 0
end
local ok, meta = pcall(cjson.decode, raw)
if not ok then
  redis.call('HDEL', lease_key, job_id)
  redis.call('ZREM', inflight_key, job_id)
  return 1
end
if tonumber(meta['expires_at']) > now then
  return 0
end
redis.call('HDEL', lease_key, job_id)
redis.call('ZREM', inflight_key, job_id)
return 1
"""

# Atomic: complete only if fence token matches.
_RELEASE_LUA = """
local lease_key = KEYS[1]
local inflight_key = KEYS[2]
local job_id = ARGV[1]
local token = ARGV[2]
local raw = redis.call('HGET', lease_key, job_id)
if not raw then
  return 0
end
local ok, meta = pcall(cjson.decode, raw)
if not ok or meta['token'] ~= token then
  return 0
end
redis.call('HDEL', lease_key, job_id)
redis.call('ZREM', inflight_key, job_id)
return 1
"""


def client() -> redis.Redis:
    """socket_timeout MUST exceed the blocking-pop timeout, or redis-py raises
    TimeoutError mid-BRPOPLPUSH and the worker dies on an idle queue."""
    global _redis
    if _redis is None:
        _redis = redis.from_url(
            settings().redis_url,
            decode_responses=True,
            socket_timeout=BLOCK_TIMEOUT + 10,
            socket_connect_timeout=5,
            health_check_interval=30,
            retry_on_timeout=True,
        )
    return _redis


def _processing_key() -> str:
    return f"{settings().queue_name}:processing:{socket.gethostname()}:{id(client())}"


def _inflight_key() -> str:
    return f"{settings().queue_name}:inflight"


def _lease_key() -> str:
    return f"{settings().queue_name}:leases"


def _delayed_key() -> str:
    return f"{settings().queue_name}:delayed"


def enqueue(kind: str, payload: dict, collection_id: str | None = None) -> str:
    """API (and anyone) may enqueue. Only the worker may reserve/reclaim."""
    job_id = str(uuid.uuid4())
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO jobs (id, kind, payload, status, collection_id) "
            "VALUES (%s, %s, %s, 'queued', %s)",
            (job_id, kind, json.dumps(payload), collection_id),
        )
        c.commit()
    client().lpush(settings().queue_name, job_id)
    return job_id


def reserve(timeout: int = BLOCK_TIMEOUT) -> dict | None:
    """Block for a job. Returns the job row plus lease_token, or None when idle.

    WORKER-ONLY. The API must never call this (api never consumes the queue).
    """
    try:
        promote_delayed()
        reclaim()
    except Exception:  # noqa: BLE001
        log.exception("queue maintenance failed")

    try:
        job_id = client().brpoplpush(settings().queue_name, _processing_key(), timeout=timeout)
    except (redis.exceptions.TimeoutError, redis.exceptions.ConnectionError):
        return None
    if not job_id:
        return None

    cfg = settings()
    token = str(uuid.uuid4())
    now = time.time()
    expires = now + max(1, int(cfg.queue_visibility_timeout_s))
    lease = json.dumps({
        "token": token,
        "worker": _processing_key(),
        "expires_at": expires,
        "reserved_at": now,
    })
    r = client()
    r.hset(_lease_key(), job_id, lease)
    r.zadd(_inflight_key(), {job_id: expires})

    with conn() as c, c.cursor() as cur:
        cur.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, started_at=now() "
            "WHERE id=%s RETURNING id, kind, payload, attempts",
            (job_id,),
        )
        row = cur.fetchone()
        c.commit()
    if row is None:
        r.lrem(_processing_key(), 1, job_id)
        r.hdel(_lease_key(), job_id)
        r.zrem(_inflight_key(), job_id)
        return None
    row = dict(row)
    row["lease_token"] = token
    return row


def _release_lease(job_id: str, lease_token: str | None) -> bool:
    """Return True if this caller still owned the lease (and it is now cleared)."""
    r = client()
    job_id = str(job_id)
    if not lease_token:
        # Best-effort clear for legacy callers / tests; prefer token-gated path.
        r.lrem(_processing_key(), 1, job_id)
        r.hdel(_lease_key(), job_id)
        r.zrem(_inflight_key(), job_id)
        return True
    owned = r.eval(_RELEASE_LUA, 2, _lease_key(), _inflight_key(), job_id, lease_token)
    r.lrem(_processing_key(), 1, job_id)
    return bool(owned)


def complete(job_id: str, error: str | None = None, lease_token: str | None = None) -> bool:
    """Finish a job. Returns False if the lease was already stolen (fenced out)."""
    if not _release_lease(str(job_id), lease_token):
        log.warning("complete ignored for job %s — lease fence mismatch (reclaimed?)", job_id)
        return False
    status = "failed" if error else "done"
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "UPDATE jobs SET status=%s, error=%s, finished_at=now() WHERE id=%s",
            (status, error, job_id),
        )
        c.commit()
    return True


def fail_or_retry(job_id: str, error: str, attempts: int,
                  lease_token: str | None = None) -> str:
    """Mark failed permanently, or re-queue with exponential backoff.

    Returns 'failed', 'requeued', or 'fenced' (lease stolen — no status change).
    """
    cfg = settings()
    max_attempts = max(1, int(cfg.queue_max_attempts))
    job_id = str(job_id)

    if not _release_lease(job_id, lease_token):
        log.warning("fail_or_retry ignored for job %s — lease fence mismatch", job_id)
        return "fenced"

    if attempts >= max_attempts:
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE jobs SET status='failed', error=%s, finished_at=now() WHERE id=%s",
                (error[:2000], job_id),
            )
            c.commit()
        return "failed"

    delay = min(2 ** attempts, 300)
    available_at = time.time() + delay
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "UPDATE jobs SET status='queued', error=%s, finished_at=NULL WHERE id=%s",
            (f"retry in {delay}s after: {error}"[:2000], job_id),
        )
        c.commit()
    client().zadd(_delayed_key(), {job_id: available_at})
    log.info("requeued job %s attempt=%d delay=%ds", job_id, attempts, delay)
    return "requeued"


def promote_delayed() -> int:
    """Move due delayed jobs onto the main queue. Returns count promoted."""
    r = client()
    now = time.time()
    due = r.zrangebyscore(_delayed_key(), "-inf", now)
    if not due:
        return 0
    pipe = r.pipeline()
    for job_id in due:
        pipe.zrem(_delayed_key(), job_id)
        pipe.lpush(settings().queue_name, job_id)
    pipe.execute()
    return len(due)


def reclaim() -> int:
    """Steal expired leases and re-queue. Exclusive via Lua CAS on the lease hash.

    Safe vs duplicate work because parse_document / build_index are idempotent on
    PIPELINE_VERSION and config_hash respectively — a reclaimed job re-runs as a no-op
    when the prior attempt already finished the durable side effects.
    """
    cfg = settings()
    r = client()
    now = time.time()
    # Scores are expires_at; anything with score <= now is eligible.
    stale = r.zrangebyscore(_inflight_key(), "-inf", now)
    if not stale:
        return 0

    processing_keys = list(r.scan_iter(match=f"{cfg.queue_name}:processing:*", count=100))
    n = 0
    for job_id in stale:
        stolen = r.eval(_RECLAIM_LUA, 2, _lease_key(), _inflight_key(), job_id, str(now))
        if not stolen:
            continue
        for pk in processing_keys:
            r.lrem(pk, 1, job_id)
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE jobs SET status='queued', "
                "error=COALESCE(error, 'reclaimed after lease expiry') "
                "WHERE id=%s AND status='running'",
                (job_id,),
            )
            c.commit()
        r.lpush(cfg.queue_name, job_id)
        n += 1
        log.warning("reclaimed job %s after lease expiry (fence stolen)", job_id)
    return n


def get(job_id: str) -> dict | None:
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM jobs WHERE id=%s", (job_id,))
        return cur.fetchone()


def depth() -> int:
    return client().llen(settings().queue_name)


def ping() -> bool:
    """True when Redis answers PING."""
    return bool(client().ping())
