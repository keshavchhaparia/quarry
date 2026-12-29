"""Optional second stage: a cross-encoder reads the question with each candidate and reorders them.

Quarry has two modes. "Fast", the default, returns the fused ranking and suits a voice turn.
"Accurate" adds this stage: better ranking for more time, so it is asked for per index
(`retrieval.rerank`) or per request (`rerank`), by a chat agent or a service with a GPU.
The measurements behind the default model and pool are in experiments/README.md.
"""
from __future__ import annotations

import asyncio
import logging
import threading

from ..config import settings

log = logging.getLogger("quarry.rerank")


class Reranker:
    """One cross-encoder, one inference at a time: running several at once on the same CPU or
    GPU only makes each of them slower (the embedder pool showed the same)."""

    def __init__(self, model_id: str, device: str, max_length: int) -> None:
        from ..adapters.embedders.sentence_transformer import _configure_threads
        _configure_threads()                      # must happen before a model loads
        from sentence_transformers import CrossEncoder
        # Half precision is faster on a GPU and slower on most server CPUs.
        dtype = "float32" if device == "cpu" else "float16"
        self.model = CrossEncoder(model_id, device=device, max_length=max_length,
                                  model_kwargs={"dtype": dtype})
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            return [float(s) for s in self.model.predict([(query, p) for p in passages])]


_loaded: Reranker | None = None
_load_lock = threading.Lock()


def _get() -> Reranker:
    """The configured reranker, loaded on first use: most deployments never need it."""
    global _loaded
    with _load_lock:
        if _loaded is None:
            cfg = settings()
            model = cfg.rerank_model or (CPU_MODEL if cfg.rerank_device == "cpu" else GPU_MODEL)
            log.info("loading reranker %s on %s", model, cfg.rerank_device)
            _loaded = Reranker(model, cfg.rerank_device, cfg.rerank_max_length)
        return _loaded


async def warm() -> None:
    await asyncio.to_thread(lambda: _get().score("warm up", ["warm up"]))


# How fast a place in either ranking loses value: with 10, first place is worth twice eleventh.
BLEND_K = 10
# The reranker's ranking counts this many times the first stage's. At 2, no kind of data in the
# benchmark got worse with either default model; the reranker alone made some worse with both.
RERANKER_SHARE = 2
# What fits where: a small model that a CPU can run in under a second, and a better one for a GPU.
CPU_MODEL = "cross-encoder/ettin-reranker-32m-v1"
GPU_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"


def blended_order(scores: list[float]) -> list[int]:
    """Positions of the candidates, best first, from their first-stage order and the reranker's scores.

    `scores` is in first-stage order.
    """
    by_reranker = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    value = [1 / (BLEND_K + place) for place in range(len(scores))]
    for place, i in enumerate(by_reranker):
        value[i] += RERANKER_SHARE / (BLEND_K + place)
    return sorted(range(len(scores)), key=lambda i: value[i], reverse=True)


async def rerank(query: str, hits: list, k: int) -> list:
    """The best k hits after the cross-encoder has its say on the first `rerank_pool` of them.

    Hits past the pool keep their place after it and have no `rerank_score`. Loading and scoring
    run in a worker thread, so fast requests are not held up meanwhile.
    """
    size = settings().rerank_pool
    pool, rest = hits[:size], hits[size:]
    passages = ["\n\n".join(filter(None, (h.heading, h.content))) for h in pool]
    scores = await asyncio.to_thread(lambda: _get().score(query, passages))
    for hit, value in zip(pool, scores):
        hit.rerank_score = value
    return ([pool[i] for i in blended_order(scores)] + rest)[:k]
