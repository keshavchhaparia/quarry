"""Questions that arrive during an encode share the next batch, without any added wait."""
from __future__ import annotations

import asyncio
import time

import numpy as np

from quarry.config import settings
from quarry.retrieval.embedder_pool import MicroBatchEmbedder


async def test_a_lone_question_is_not_delayed_and_a_burst_is_batched():
    assert settings().embed_batch_window_ms == 0
    batches = []

    class SlowEmbedder:
        def encode(self, texts, is_query):
            batches.append(len(texts))
            time.sleep(0.05)
            return np.array([[float(t)] for t in texts])

    pool = MicroBatchEmbedder.__new__(MicroBatchEmbedder)
    pool.name, pool.embedder = "slow", SlowEmbedder()
    pool._queue, pool._lock, pool._runner = [], asyncio.Lock(), None

    first = asyncio.create_task(pool.encode_one("0"))
    await asyncio.sleep(0.02)                       # the first encode is running by now
    rest = await asyncio.gather(*(pool.encode_one(str(n)) for n in range(1, 9)))
    assert batches == [1, 8]
    assert [v[0] for v in [await first, *rest]] == list(range(9))


async def test_boot_warms_the_default_and_every_active_embedder(monkeypatch):
    from unittest.mock import MagicMock

    from quarry.api import app
    monkeypatch.setenv("QUARRY_DEFAULT_EMBEDDER", "granite-small")
    settings.cache_clear()
    cursor = MagicMock()
    cursor.fetchall.return_value = [{"name": "gte-base"}, {"name": "granite-small"}]
    conn = MagicMock()
    conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cursor
    warmed = []

    def pool_for(name):
        async def warm():
            warmed.append(name)
            if name == "gte-base":
                raise RuntimeError("no such file")
        return MagicMock(warm=warm)

    monkeypatch.setattr(app, "conn", conn)
    monkeypatch.setattr(app.embedder_pool, "pool_for", pool_for)
    await app._warm_embedders()
    assert warmed == ["granite-small", "gte-base"]
    assert app._embedder_probe["ok"] is True
    settings.cache_clear()
