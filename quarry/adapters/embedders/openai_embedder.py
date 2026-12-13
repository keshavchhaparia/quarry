"""Hosted embedder. Registered for completeness and for A/B comparison — NOT the default.

Measured 387ms p50 from an India host against 9.6ms for a local model; roughly 115ms
us-east equivalent after subtracting known route inflation. Its only quality edge in our
benchmark was recall@1 (0.71 vs 0.54), which matters when you send ONE chunk. We send four.

Using it in a live path also means inheriting its p95 (438ms vs p50 387ms), its rate
limits and its outages.
"""
from __future__ import annotations

import os

import numpy as np

from ..base import EMBEDDERS


@EMBEDDERS.register("openai-3-small")
class OpenAIEmbedder:
    model_id = "text-embedding-3-small"
    dim = 1536

    def __init__(self) -> None:
        self._client = None

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is required for the openai-3-small embedder")
            self._client = OpenAI(api_key=key)
        return self._client

    def warm(self) -> None:
        pass  # nothing local to load

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[list[float]] = []
        client = self._ensure()
        for i in range(0, len(texts), 256):
            resp = client.embeddings.create(
                model=self.model_id, input=[t[:8000] for t in texts[i:i + 256]])
            out.extend(d.embedding for d in resp.data)
        v = np.asarray(out, dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
