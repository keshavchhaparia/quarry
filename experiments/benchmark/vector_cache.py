"""Document vectors on disk, so no text is embedded twice by the same model.

The key is the model and the exact text that is embedded, so a chunking change only embeds the
chunks that are new. Queries are never cached: their encode time is part of what is measured.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np


class VectorCache:
    def __init__(self, folder: Path, model: str):
        folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / f"{model}.sqlite", timeout=60, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, vector BLOB) WITHOUT ROWID")

    @staticmethod
    def key(text: str) -> bytes:
        return hashlib.sha256(text.encode()).digest()

    def get(self, texts: list[str]) -> list[np.ndarray | None]:
        out = []
        for t in texts:
            row = self.db.execute("SELECT vector FROM vectors WHERE key = ?", (self.key(t),)).fetchone()
            out.append(None if row is None else np.frombuffer(row[0], dtype=np.float32))
        return out

    def put(self, texts: list[str], vectors) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                                [(self.key(t), np.asarray(v, dtype=np.float32).tobytes())
                                 for t, v in zip(texts, vectors)])


def cached(embedder_class: type, folder: Path) -> type:
    """The same embedder, looking documents up in the cache first."""

    class Cached(embedder_class):
        def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
            if is_query or not texts:
                return super().encode(texts, is_query)
            if not hasattr(self, "_cache"):
                self._cache = VectorCache(folder, self.name)
            found = self._cache.get(texts)
            missing = [i for i, v in enumerate(found) if v is None]
            if missing:
                fresh = super().encode([texts[i] for i in missing])
                self._cache.put([texts[i] for i in missing], fresh)
                for i, v in zip(missing, fresh):
                    found[i] = v
            return np.stack(found)

    return Cached
