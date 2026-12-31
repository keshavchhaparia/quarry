"""Some models need words in front of a question, and never in front of a document."""
from __future__ import annotations

import numpy as np
import pytest

from quarry.adapters import embedders  # noqa: F401  (registers them)
from quarry.adapters.base import EMBEDDERS


class Recorder:
    def encode(self, texts, **_):
        self.texts = texts
        return np.ones((len(texts), 2), dtype=np.float32)


@pytest.mark.parametrize("name, start", [
    ("qwen3-0.6b", "Instruct: "), ("bge-small", "Represent this sentence"), ("granite-small", "")])
def test_only_questions_get_the_prefix(name, start, monkeypatch):
    embedder, model = EMBEDDERS.create(name), Recorder()
    monkeypatch.setattr(embedder, "_ensure", lambda: model)
    embedder.encode(["how do I reset it"], is_query=True)
    assert model.texts[0].startswith(start) and model.texts[0].endswith("how do I reset it")
    assert (model.texts[0] == "how do I reset it") == (start == "")
    embedder.encode(["a document"])
    assert model.texts == ["a document"]


def test_the_same_through_a_tei_server(monkeypatch):
    embedder, sent = EMBEDDERS.create("tei-qwen3-0.6b"), []

    class Client:
        def post(self, url, json):
            sent.append(json["input"][0])
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"index": 0, "embedding": [1.0] * embedder.dim}]}
    monkeypatch.setenv("QUARRY_TEI_URL", "http://tei")
    monkeypatch.setattr(embedder, "_ensure", Client)
    embedder.encode(["a question"], is_query=True)
    embedder.encode(["a document"])
    assert sent[0].startswith("Instruct: ") and sent[0].endswith("a question") and sent[1] == "a document"
