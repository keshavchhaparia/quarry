"""Text Embeddings Inference (TEI) — HuggingFace's Rust embedding server.

Why this exists as an option: on a Railway CPU container, the Python/torch path measured

    bge-small  p95  17 ms   PASS
    gte-base   p95  45 ms   PASS, but only 9% inside a 50 ms budget
    qwen3-0.6b p95 100 ms   FAIL — 2x over

Qwen3 is the model that actually matched text-embedding-3-small on retrieval quality
(0.93/0.93 vs gte-base's 0.85/0.90), so the interesting question is whether it can be
made affordable rather than whether it is good.

TEI should help on two fronts the Python path cannot:

  * no Python/torch per-request overhead — it is Rust
  * token-aware DYNAMIC batching, which forms batches under sparse traffic. Our own
    micro-batching only helps when requests happen to arrive together; measured
    qwen3 was 68 ms alone but 28 ms/query at batch-8, so batching is exactly the lever.

Deployment notes that cost time if missed:
  * use the `cpu-*` image tag. Default tags are CUDA builds and **Railway has no GPUs**;
    they will not start.
  * reach it over Railway private networking (`*.railway.internal`). An internal hop
    measured 0.19-1.5 ms, so a sibling inference service is effectively free in network
    terms — the model is the cost, not the hop.

The embedding MUST match the one used at index time, so an index built with `gte-base`
locally and queried through TEI serving `thenlper/gte-base` is fine (same weights), but
swapping the served model silently breaks every index built against the old one.
"""
from __future__ import annotations

import os

import numpy as np

from ..base import EMBEDDERS, QWEN3_QUERY_PREFIX


class _TEIBase:
    """Calls a TEI server's OpenAI-compatible /v1/embeddings endpoint."""
    model_id: str = ""
    dim: int = 0
    query_prefix: str = ""
    env_url: str = "QUARRY_TEI_URL"

    def __init__(self) -> None:
        self._client = None

    @property
    def base_url(self) -> str:
        url = os.environ.get(self.env_url)
        if not url:
            raise RuntimeError(
                f"{self.env_url} is not set. Point it at the TEI service, e.g. "
                f"http://tei.railway.internal:3000")
        return url.rstrip("/")

    def _ensure(self):
        if self._client is None:
            import httpx
            # A short timeout on purpose: this sits on the caller's latency path, and a
            # slow embedder should fail fast rather than stall a voice turn.
            self._client = httpx.Client(timeout=float(os.environ.get("QUARRY_TEI_TIMEOUT", "5")))
        return self._client

    def warm(self) -> None:
        try:
            self.encode(["warmup"], is_query=True)
        except Exception:                                      # noqa: BLE001
            pass

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = self.query_prefix if is_query else ""
        r = self._ensure().post(
            f"{self.base_url}/v1/embeddings",
            json={"input": [prefix + t for t in texts], "model": self.model_id or "tei"},
        )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
        v = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        if v.shape[1] != self.dim:
            raise ValueError(
                f"TEI returned {v.shape[1]}-dim vectors but this adapter expects "
                f"{self.dim}. The served MODEL_ID does not match — every index built "
                f"against this adapter would be silently corrupted.")
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


@EMBEDDERS.register("tei-gte-base")
class TeiGteBase(_TEIBase):
    model_id = "thenlper/gte-base"
    dim = 768


@EMBEDDERS.register("tei-qwen3-0.6b")
class TeiQwen3(_TEIBase):
    model_id = "Qwen/Qwen3-Embedding-0.6B"
    dim = 1024
    query_prefix = QWEN3_QUERY_PREFIX
