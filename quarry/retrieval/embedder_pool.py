"""Micro-batching embedder pool for the QUERY path.

This is not an optimisation, it is a requirement. Measured behaviour of the embedding
model under concurrency:

    threads   per-query p50   aggregate
       1          13.3 ms       77 q/s
       2          21.4 ms       93 q/s
       4          50.4 ms       80 q/s
       8         109.0 ms       73 q/s     <- throughput FLAT, latency 8x worse

Threading gains nothing (the GIL plus torch's own internal threading) and destroys tail
latency. Batching instead:

    batch 1   12.1 ms/query      82 q/s
    batch 8    1.36 ms/query    733 q/s
    batch 32   0.70 ms/query  1,420 q/s

So: collect requests arriving within a short window, encode them as ONE batch, fan the
results back. 1000 calls/min x 20 turns needs 333 q/s — batch-8 clears it on one process.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from ..adapters.base import EMBEDDERS
from ..config import settings


@dataclass
class _Request:
    text: str
    future: asyncio.Future = field(default_factory=asyncio.Future)


class MicroBatchEmbedder:
    """One instance per embedder name, per process."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.embedder = EMBEDDERS.create(name)
        self.dim = self.embedder.dim
        self._queue: list[_Request] = []
        self._lock = asyncio.Lock()
        self._runner: asyncio.Task | None = None

    async def warm(self) -> None:
        await asyncio.to_thread(self.embedder.warm)

    async def encode_one(self, text: str) -> np.ndarray:
        req = _Request(text=text)
        async with self._lock:
            self._queue.append(req)
            if self._runner is None or self._runner.done():
                self._runner = asyncio.create_task(self._drain())
        return await req.future

    async def _drain(self) -> None:
        """Drain in a LOOP until the queue is genuinely empty.

        The previous version scheduled at most one follow-up drain, and only if the queue
        was non-empty at the instant the batch was taken. The encode then ran for ~43 ms
        OUTSIDE the lock, and any request arriving during that window saw `_runner` still
        un-finished, so it queued WITHOUT scheduling a drain — and nothing was left to
        collect it. It sat there until some later request happened to find the runner done.

        Under a steady stream that resolves quickly and only shows up as tail latency; on
        a quiet endpoint the request simply hangs. Production showed both: avg batch size
        1.22 (coalescing almost never happened), a p99 of 1.6 s against a 58 ms p50, and a
        single observed 60 s client timeout.

        Looping here means the drain owns the queue until it is empty, so a request that
        arrives mid-encode is picked up by the very next iteration. `_runner` is cleared
        under the lock before returning, so the next arrival starts a fresh runner.
        """
        cfg = settings()
        while True:
            await asyncio.sleep(cfg.embed_batch_window_ms / 1000)
            async with self._lock:
                if not self._queue:
                    self._runner = None
                    return
                batch = self._queue[: cfg.embed_max_batch]
                self._queue = self._queue[cfg.embed_max_batch :]
            try:
                t0 = time.perf_counter()
                vecs = await asyncio.to_thread(
                    self.embedder.encode, [r.text for r in batch], True)
                elapsed = (time.perf_counter() - t0) * 1000
                for req, vec in zip(batch, vecs):
                    if not req.future.done():
                        req.future.set_result(vec)
                _STATS.record(self.name, len(batch), elapsed)
            except Exception as exc:                      # noqa: BLE001
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)


class _Stats:
    def __init__(self) -> None:
        self.batches = 0
        self.items = 0
        self.total_ms = 0.0

    def record(self, name: str, size: int, ms: float) -> None:
        self.batches += 1
        self.items += size
        self.total_ms += ms

    def snapshot(self) -> dict:
        return {
            "batches": self.batches,
            "items": self.items,
            "avg_batch_size": round(self.items / self.batches, 2) if self.batches else 0,
            "avg_ms_per_batch": round(self.total_ms / self.batches, 2) if self.batches else 0,
            "avg_ms_per_item": round(self.total_ms / self.items, 3) if self.items else 0,
        }


_STATS = _Stats()
_POOLS: dict[str, MicroBatchEmbedder] = {}


def pool_for(name: str) -> MicroBatchEmbedder:
    """Lazily create one pool per embedder. Keep the number of distinct embedders SMALL —
    each is another model resident in every query-api worker."""
    if name not in _POOLS:
        _POOLS[name] = MicroBatchEmbedder(name)
    return _POOLS[name]


def stats() -> dict:
    return _STATS.snapshot()
