"""Local embedders. These are the default path — measured 9.6ms versus ~115ms for a
hosted API from us-east, with better tail behaviour and no rate limits.

The default, granite-small, was chosen on public data: see experiments/benchmark. An earlier
comparison, on a 41-question golden set (same chunks, only the embedder varied):

    gte-base    768d  R@600w 0.85  R@5 0.90  R@1 0.58   9.6ms
    bge-small   384d  R@600w 0.85  R@5 0.85  R@1 0.51   8.3ms
    qwen3-0.6b 1024d  R@600w 0.93  R@5 0.93  R@1 0.54  28.1ms   <- ties the API on budget metrics
    (openai text-embedding-3-small: R@600w 0.93, R@5 0.93, R@1 0.71, ~387ms from IN)

Model FAMILY beat parameter count: gte-base outscored bge-large (1024d, 29ms) on R@5
at a third of the latency. Do not assume bigger is better.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from ..base import EMBEDDERS, QWEN3_QUERY_PREFIX

log = logging.getLogger("quarry.embedder")


def _container_cores() -> int:
    """How many cores this process may ACTUALLY use.

    os.cpu_count() reports the HOST's cores, which inside a container is a lie. torch
    sizes its thread pool from it and then those threads fight over a cgroup slice.
    Measured on Railway (host reports 48 cores):

        threads=48 -> 1796 ms      <- torch's default. 58x slower.
        threads=8  ->   31 ms      <- what the container can actually run
        threads=4  ->   39 ms
        threads=1  ->  112 ms

    One un-set environment variable was the entire difference between failing a 100ms
    latency budget by 20x and passing it comfortably.
    """
    # cgroup v2
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(float(quota) / float(period)))
    except Exception:  # noqa: BLE001
        pass
    # cgroup v1
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // per)
    except Exception:  # noqa: BLE001
        pass
    try:
        return len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return os.cpu_count() or 1


_THREADS_SET = False


def _configure_threads() -> None:
    """Cap torch's thread pool once, before any model is loaded."""
    global _THREADS_SET
    if _THREADS_SET:
        return
    _THREADS_SET = True
    override = os.environ.get("QUARRY_TORCH_THREADS")
    n = int(override) if override else min(_container_cores(), 8)
    try:
        import torch
        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not set torch threads: %s", exc)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    log.info("torch threads capped at %d (container cores=%d, host reports %s)",
             n, _container_cores(), os.cpu_count())


class _STBase:
    """Wraps a sentence-transformers model. Loading is lazy and guarded, because the
    first encode after boot costs 1-2s and must never happen inside a request."""
    model_id: str = ""
    dim: int = 0
    query_prefix: str = ""
    passage_prefix: str = ""
    english_only: bool = False

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    _configure_threads()      # MUST happen before the model loads
                    from sentence_transformers import SentenceTransformer
                    from ...config import settings
                    # float32 always: gte-base is stored in half precision, current libraries
                    # load it that way, and most server CPUs are far slower in it.
                    self._model = SentenceTransformer(
                        self.model_id, device=settings().embed_device,
                        model_kwargs={"dtype": "float32"})
        return self._model

    def warm(self) -> None:
        self.encode(["warmup"], is_query=True)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = self.query_prefix if is_query else self.passage_prefix
        payload = [prefix + t for t in texts] if prefix else texts
        # batch_size here is the INTERNAL torch batch; request-level batching happens
        # in retrieval/embedder_pool.py, which is what makes the query path scale.
        return self._ensure().encode(
            payload, normalize_embeddings=True, batch_size=32, show_progress_bar=False,
        ).astype(np.float32)


@EMBEDDERS.register("gte-base")
class GteBase(_STBase):
    model_id = "thenlper/gte-base"
    dim = 768
    english_only = True


@EMBEDDERS.register("granite-small")
class GraniteSmall(_STBase):
    model_id = "ibm-granite/granite-embedding-small-english-r2"      # Apache 2.0
    dim = 384
    english_only = True


@EMBEDDERS.register("granite-multilingual")
class GraniteMultilingual(_STBase):
    """For knowledge bases that are not in English."""
    model_id = "ibm-granite/granite-embedding-97m-multilingual-r2"    # Apache 2.0
    dim = 384


@EMBEDDERS.register("bge-small")
class BgeSmall(_STBase):
    model_id = "BAAI/bge-small-en-v1.5"
    dim = 384
    english_only = True
    # bge models want this prefix on QUERIES only; passages go in bare.
    query_prefix = "Represent this sentence for searching relevant passages: "


@EMBEDDERS.register("qwen3-0.6b")
class Qwen3Embedding(_STBase):
    model_id = "Qwen/Qwen3-Embedding-0.6B"
    dim = 1024
    query_prefix = QWEN3_QUERY_PREFIX
