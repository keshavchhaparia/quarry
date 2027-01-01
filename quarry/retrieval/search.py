"""One message against one index: correct typos, find its questions, embed, retrieve, and rerank when asked.

Both endpoints call this, so an index answers the same way whichever one is used. A setting comes
from the request, then the index's config, then the default.
"""
from __future__ import annotations

import asyncio
import time
from typing import NamedTuple

import numpy as np

from ..config import settings
from . import embedder_pool, query, questions, rerank, spelling

DEFAULTS = {"hybrid_weight": query.DEFAULT_HYBRID_WEIGHT, "candidates": query.DEFAULT_CANDIDATES,
            "expand_parents": True, "mmr_lambda": 1.0, "rerank": False,
            "correct_spelling": True, "split_questions": True}


class Found(NamedTuple):
    hits: list[query.Hit]
    timings: dict[str, float]           # milliseconds per stage
    question: str                       # as searched, with typos corrected
    parts: list[str]                    # the questions searched one by one, when it held several


async def search(index: dict, question: str, *, k: int | None = None, metadata_filter: dict | None = None,
                 **requested) -> Found:
    """`index` is a row of `indexes`; `requested` overrides DEFAULTS.

    Database calls run in a worker thread: on the event loop it would hold up every other
    request, including the ones waiting to be embedded together.
    """
    configured = (index["config"] or {}).get("retrieval", {})
    options = {**DEFAULTS, **{name: value for source in (configured, requested)
                              for name, value in source.items() if name in DEFAULTS and value is not None}}
    use_reranker = options.pop("rerank")
    k = query.clamp_k(k, configured.get("k"))

    encode = embedder_pool.pool_for(index["embedder_name"]).encode_one
    split = questions.split if options.pop("split_questions") else lambda message: []

    def embed(message):
        """The message, and each question in it when it holds several."""
        texts = [message, *split(message)]
        return texts, asyncio.gather(*map(encode, texts))

    timings = {}
    t0 = time.perf_counter()
    texts, encoding = embed(question)
    if options.pop("correct_spelling"):
        # Side by side: most questions have no typo, and then the check costs no time.
        vectors, corrected = await asyncio.gather(
            encoding, asyncio.to_thread(spelling.correct, str(index["id"]), question))
        if corrected != question:
            question = corrected
            texts, encoding = embed(question)
            vectors = await encoding
    else:
        vectors = await encoding
    timings["embed"] = (time.perf_counter() - t0) * 1000

    found = await asyncio.gather(*(asyncio.to_thread(
        query.retrieve, index_id=str(index["id"]), embedding_dim=index["embedding_dim"],
        query_text=text, query_vector=np.asarray(vector),
        k=max(k, settings().rerank_pool) if use_reranker else k,
        metadata_filter=metadata_filter, ann=index.get("ann_index", False), **options)
        for text, vector in zip(texts, vectors)))
    results = [hits for hits, _ in found]
    timings["query"] = max(ms for _, ms in found)               # they run at the same time
    if use_reranker:
        t0 = time.perf_counter()
        results = [await rerank.rerank(text, hits, k) for text, hits in zip(texts, results)]
        timings["rerank"] = (time.perf_counter() - t0) * 1000
    return Found(questions.in_turn(results, k), timings, question, texts[1:])
