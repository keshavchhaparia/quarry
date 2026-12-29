"""The accurate mode: who asks for it, what the cross-encoder sees, and how hits are reordered."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from quarry.retrieval import rerank
from quarry.retrieval.query import Hit


def hit(n, heading=None):
    return Hit(chunk_id=n, document_id="d", content=f"text {n}", heading=heading, score=1 / n,
               vector_rank=n, keyword_rank=None, meta={})


@pytest.fixture
def fake_model(monkeypatch):
    """Scores a passage by its number, so the last candidate becomes the best."""
    seen = []

    class Fake:
        def score(self, query, passages):
            seen.append((query, passages))
            return [float(p.split()[-1]) for p in passages]

    monkeypatch.setattr(rerank, "_loaded", Fake())
    return seen


async def test_reorders_the_pool_and_keeps_the_rest_after_it(fake_model, monkeypatch):
    monkeypatch.setenv("QUARRY_RERANK_POOL", "3")
    hits = await rerank.rerank("q", [hit(n) for n in range(1, 6)], k=4)
    assert [h.chunk_id for h in hits] == [3, 2, 1, 4]
    assert [h.rerank_score for h in hits] == [3.0, 2.0, 1.0, None]


async def test_the_model_reads_the_heading_too(fake_model):
    await rerank.rerank("q", [hit(1, heading="Billing > Refunds")], k=1)
    assert fake_model == [("q", ["Billing > Refunds\n\ntext 1"])]


@pytest.mark.parametrize("index_setting, request_setting, expected", [
    (None, None, False), (True, None, True), (None, True, True), (True, False, False)])
def test_index_or_request_turns_it_on(fake_model, index_setting, request_setting, expected):
    retrieval = {"k": 2} if index_setting is None else {"k": 2, "rerank": index_setting}
    index = {"id": "i", "status": "ready", "embedder_name": "gte-base", "embedding_dim": 768,
             "config": {"retrieval": retrieval}}
    cursor, pool = MagicMock(), MagicMock()
    cursor.fetchone.return_value = index

    async def encode_one(text):
        return [0.0] * 768

    pool.encode_one = encode_one
    asked_for = {}

    def retrieve(**kwargs):
        asked_for.update(kwargs)
        return [hit(n) for n in range(1, kwargs["k"] + 1)], 1.0

    body = {"kb_id": "c", "query": "q"} | ({} if request_setting is None else {"rerank": request_setting})
    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"), \
         patch("quarry.api.routes.conn") as conn, \
         patch("quarry.retrieval.search.embedder_pool.pool_for", return_value=pool), \
         patch("quarry.retrieval.search.query.retrieve", side_effect=retrieve):
        conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cursor
        from quarry.api.app import app
        with TestClient(app) as client:
            response = client.post("/v1/retrieve", json=body, headers={"Authorization": "Bearer test-token"}).json()
    assert ("rerank" in response["timings_ms"]) is expected
    assert asked_for["k"] == (10 if expected else 2)
    assert [h["chunk_id"] for h in response["hits"]] == ([10, 9] if expected else [1, 2])
