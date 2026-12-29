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
