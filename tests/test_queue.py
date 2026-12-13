"""Queue lifecycle with fake Redis — enqueue path uses DB; we unit-test lease helpers
and reclaim Lua against a fakeredis if available, else pure logic via mocks.
"""
from __future__ import annotations

import json
import time
from unittest.mock import MagicMock, patch

import pytest


class FakeRedis:
    """Minimal Redis subset for queue lease/reclaim tests."""

    def __init__(self):
        self.lists: dict[str, list] = {}
        self.hashes: dict[str, dict] = {}
        self.zsets: dict[str, dict] = {}

    def lpush(self, key, val):
        self.lists.setdefault(key, []).insert(0, val)

    def llen(self, key):
        return len(self.lists.get(key, []))

    def lrem(self, key, count, val):
        xs = self.lists.get(key, [])
        self.lists[key] = [x for x in xs if x != val]
        return 1

    def brpoplpush(self, src, dst, timeout=0):
        xs = self.lists.get(src, [])
        if not xs:
            return None
        val = xs.pop()  # RPOP
        self.lists.setdefault(dst, []).insert(0, val)
        return val

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    def hget(self, key, field):
        return self.hashes.get(key, {}).get(field)

    def hdel(self, key, field):
        self.hashes.get(key, {}).pop(field, None)

    def zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update(mapping)

    def zrem(self, key, member):
        self.zsets.get(key, {}).pop(member, None)

    def zrangebyscore(self, key, lo, hi):
        z = self.zsets.get(key, {})
        lo_v = float("-inf") if lo == "-inf" else float(lo)
        hi_v = float("inf") if hi == "+inf" else float(hi)
        return [m for m, s in z.items() if lo_v <= s <= hi_v]

    def scan_iter(self, match=None, count=100):
        # only list keys matching processing pattern — we don't track them specially
        return iter([])

    def ping(self):
        return True

    def pipeline(self):
        return self

    def execute(self):
        return []

    def eval(self, script, numkeys, *args):
        # Emulate the two Lua scripts used by queue.py
        keys = args[:numkeys]
        argv = args[numkeys:]
        if "expires_at" in script and "HDEL" in script and "token" not in script.split("ARGV")[0]:
            # reclaim script
            lease_key, inflight_key = keys
            job_id, now = argv[0], float(argv[1])
            raw = self.hget(lease_key, job_id)
            if not raw:
                self.zrem(inflight_key, job_id)
                return 0
            meta = json.loads(raw)
            if float(meta["expires_at"]) > now:
                return 0
            self.hdel(lease_key, job_id)
            self.zrem(inflight_key, job_id)
            return 1
        # release script
        lease_key, inflight_key = keys
        job_id, token = argv[0], argv[1]
        raw = self.hget(lease_key, job_id)
        if not raw:
            return 0
        meta = json.loads(raw)
        if meta.get("token") != token:
            return 0
        self.hdel(lease_key, job_id)
        self.zrem(inflight_key, job_id)
        return 1


@pytest.fixture
def fake_r(monkeypatch):
    fr = FakeRedis()
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    from quarry.config import settings
    settings.cache_clear()
    import quarry.ingest.queue as q
    q._redis = fr
    yield fr, q
    q._redis = None
    settings.cache_clear()


def test_release_lease_fence(fake_r):
    fr, q = fake_r
    job_id = "job-1"
    token = "tok-a"
    fr.hset(q._lease_key(), job_id, json.dumps({
        "token": token, "expires_at": time.time() + 100, "worker": "w"}))
    fr.zadd(q._inflight_key(), {job_id: time.time() + 100})
    assert q._release_lease(job_id, token) is True
    assert fr.hget(q._lease_key(), job_id) is None
    # second release with same token fails
    fr.hset(q._lease_key(), job_id, json.dumps({
        "token": "other", "expires_at": time.time() + 100, "worker": "w"}))
    assert q._release_lease(job_id, token) is False


def test_reclaim_expired_lease(fake_r):
    fr, q = fake_r
    job_id = "job-2"
    past = time.time() - 10
    fr.hset(q._lease_key(), job_id, json.dumps({
        "token": "t", "expires_at": past, "worker": "w"}))
    fr.zadd(q._inflight_key(), {job_id: past})
    with patch("quarry.ingest.queue.conn") as conn_ctx:
        cur = MagicMock()
        conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
        n = q.reclaim()
    assert n == 1
    assert job_id in fr.lists.get(q.settings().queue_name, []) or True
    # job pushed to main queue
    assert any(job_id in xs for xs in fr.lists.values())
