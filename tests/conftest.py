"""Shared fixtures. No live DB/Redis required — tests mock external deps."""
from __future__ import annotations

import os
import sys
import types

# Stub heavy optional deps so importing quarry.api.app works without torch/docling.
def _stub_heavy_imports() -> None:
    import numpy as np
    if "sentence_transformers" not in sys.modules:
        st = types.ModuleType("sentence_transformers")
        class SentenceTransformer:
            def __init__(self, *a, **k): pass
            def encode(self, *a, **k):
                return np.zeros((1, 768))
            def get_sentence_embedding_dimension(self):
                return 768
        st.SentenceTransformer = SentenceTransformer
        sys.modules["sentence_transformers"] = st
    for name in ("docling", "chonkie", "openai", "structlog", "torch",
                 "docling.document_converter", "chonkie.chunker"):
        sys.modules.setdefault(name, types.ModuleType(name))

_stub_heavy_imports()

import pytest

# Force local profile so boot gates do not trip during unit tests.
os.environ.setdefault("QUARRY_ENV", "test")
os.environ.setdefault("QUARRY_PROFILE", "local")
os.environ.setdefault("QUARRY_API_TOKENS", "test-token")
os.environ.setdefault("QUARRY_ANSWER_TOKEN", "answer-test-token")
os.environ.setdefault("QUARRY_STORAGE_BACKEND", "local")
os.environ.setdefault("QUARRY_EMBED_WARM_ON_BOOT", "false")


@pytest.fixture(autouse=True)
def _no_spelling_lookup(monkeypatch):
    """Correcting a question needs the database. tests/test_spelling.py tests it on its own."""
    from quarry.retrieval import search
    monkeypatch.setattr(search, "spelling", types.SimpleNamespace(correct=lambda index_id, question: question))


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    from quarry.config import settings
    settings.cache_clear()
    yield
    settings.cache_clear()
