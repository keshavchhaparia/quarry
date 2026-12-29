"""How the local embedder loads its model: explicit device, always single precision."""
from __future__ import annotations

import sys

import pytest


@pytest.mark.parametrize("env, expected", [(None, "cpu"), ("cuda", "cuda")])
def test_device_from_settings_and_single_precision(monkeypatch, env, expected):
    from quarry.adapters.embedders.sentence_transformer import GteBase
    from quarry.config import settings

    seen = {}

    class FakeModel:
        def __init__(self, model_id, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(sys.modules["sentence_transformers"], "SentenceTransformer", FakeModel)
    if env:
        monkeypatch.setenv("QUARRY_EMBED_DEVICE", env)
    settings.cache_clear()
    GteBase()._ensure()
    assert seen == {"device": expected, "model_kwargs": {"dtype": "float32"}}
