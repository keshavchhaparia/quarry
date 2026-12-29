"""The benchmark's own arithmetic: metrics, intervals and the vector cache."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "benchmark"))

from public_data import merge_copies  # noqa: E402
from scoring import mean_interval, score  # noqa: E402
from vector_cache import cached  # noqa: E402


def test_repeated_documents_count_once():
    s = score(["a", "a", "b"], {"b": 1})
    assert s["ndcg@10"] == pytest.approx(1 / math.log2(3))
    assert s["recall@5"] == 1.0


def test_grades_set_the_ideal_order():
    assert score(["x", "y"], {"x": 2, "y": 1})["ndcg@10"] == pytest.approx(1.0)
    assert score(["y", "x"], {"x": 2, "y": 1})["ndcg@10"] < 1.0


def test_excluded_document_leaves_no_gap():
    assert score(["self", "a"], {"a": 1}, exclude=["self"])["ndcg@10"] == 1.0


def test_no_results_scores_zero():
    assert score([], {"a": 1}) == {"ndcg@10": 0.0, "recall@5": 0.0, "recall@10": 0.0}


def test_each_set_weighs_the_same_in_the_average():
    mean, low, high = mean_interval([np.ones(1000), np.zeros(10)])
    assert mean == low == high == 0.5


def test_cache_encodes_a_document_once_and_never_caches_queries(tmp_path):
    calls = []

    class Fake:
        name = "fake"

        def encode(self, texts, is_query=False):
            calls.append((tuple(texts), is_query))
            return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    embedder = cached(Fake, tmp_path)()
    embedder.encode(["a", "bb"])
    again = embedder.encode(["bb", "ccc", "a"])
    assert again[:, 0].tolist() == [2.0, 3.0, 1.0]
    embedder.encode(["a"], is_query=True)
    assert calls == [(("a", "bb"), False), (("ccc",), False), (("a",), True)]


def test_a_copy_of_the_right_document_is_the_same_document():
    docs = [{"id": i, "title": "", "text": text} for i, text in (("a", "same"), ("b", "other"), ("c", "same"))]
    kept, questions = merge_copies(docs, [{"text": "q", "gold": {"c": 2}}])
    assert [d["id"] for d in kept] == ["a", "b"]
    assert questions[0]["gold"] == {"a": 2}
