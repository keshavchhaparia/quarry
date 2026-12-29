"""One question against one index: embed, retrieve, and rerank when asked.

Both endpoints call this, so an index answers the same way whichever one is used. A setting comes
from the request, then the index's config, then the default.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np

from ..config import settings
from . import embedder_pool, query, rerank

DEFAULTS = {"hybrid_weight": query.DEFAULT_HYBRID_WEIGHT, "candidates": query.DEFAULT_CANDIDATES,
            "expand_parents": True, "mmr_lambda": 1.0, "rerank": False}


async def search(index: dict, question: str, *, k: int | None = None, metadata_filter: dict | None = None,
                 **requested) -> tuple[list[query.Hit], dict[str, float]]:
    """(hits, milliseconds per stage). `index` is a row of `indexes`; `requested` overrides DEFAULTS.

    The database call runs in a worker thread: on the event loop it would hold up every other
    request, including the ones waiting to be embedded together.
    """
    configured = (index["config"] or {}).get("retrieval", {})
    options = {**DEFAULTS, **{name: value for source in (configured, requested)
                              for name, value in source.items() if name in DEFAULTS and value is not None}}
    use_reranker = options.pop("rerank")
    k = query.clamp_k(k, configured.get("k"))

    timings = {}
    t0 = time.perf_counter()
    vector = await embedder_pool.pool_for(index["embedder_name"]).encode_one(question)
    timings["embed"] = (time.perf_counter() - t0) * 1000
    hits, timings["query"] = await asyncio.to_thread(
        query.retrieve, index_id=str(index["id"]), embedding_dim=index["embedding_dim"],
        query_text=question, query_vector=np.asarray(vector),
        k=max(k, settings().rerank_pool) if use_reranker else k,
        metadata_filter=metadata_filter, ann=index.get("ann_index", False), **options)
    if use_reranker:
        t0 = time.perf_counter()
        hits = await rerank.rerank(question, hits, k)
        timings["rerank"] = (time.perf_counter() - t0) * 1000
    return hits, timings
