"""Retrieve happy path — asserts hits/chunks in the response, not just HTTP 200."""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@dataclass
class FakeHit:
    chunk_id: int
    document_id: str
    content: str
    heading: str | None
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    meta: dict


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "tok")
    monkeypatch.setenv("QUARRY_EMBED_WARM_ON_BOOT", "false")
    from quarry.config import settings
    settings.cache_clear()
    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"):
        from quarry.api.app import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c
    settings.cache_clear()


def test_retrieve_returns_hits_with_content(client):
    idx = {
        "id": "idx-1",
        "collection_id": "col-1",
        "status": "ready",
        "embedder_name": "gte-base",
        "embedding_dim": 768,
        "config": {"retrieval": {"k": 2, "hybrid_weight": 0.25, "candidates": 10}},
    }
    hits = [
        FakeHit(chunk_id=1, document_id="doc-1", content="battery charges at 25C",
                heading="Charging", score=0.9, vector_rank=1, keyword_rank=2, meta={}),
        FakeHit(chunk_id=2, document_id="doc-1", content="store between 15-25C",
                heading="Storage", score=0.8, vector_rank=2, keyword_rank=1, meta={}),
    ]

    async def fake_encode_one(text):
        return [0.0] * 768

    pool = MagicMock()
    pool.encode_one = fake_encode_one

    with patch("quarry.api.routes.conn") as conn_ctx, \
         patch("quarry.retrieval.search.embedder_pool.pool_for", return_value=pool), \
         patch("quarry.retrieval.search.query.retrieve", return_value=(hits, 1.5)):
        cur = MagicMock()
        cur.fetchone.return_value = idx
        conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
        r = client.post(
            "/v1/retrieve",
            headers={"Authorization": "Bearer tok"},
            json={"kb_id": "col-1", "query": "charging temperature", "k": 2},
        )

    assert r.status_code == 200, r.text
    body = r.json()
    assert "hits" in body
    assert len(body["hits"]) == 2
    assert body["hits"][0]["content"]
    assert "battery" in body["hits"][0]["content"].lower()
    assert body["index_id"] == "idx-1"


def test_retrieve_returns_similarity_and_null_for_keyword_only(client):
    idx = {
        "id": "idx-1", "collection_id": "col-1", "status": "ready",
        "embedder_name": "gte-base", "embedding_dim": 768, "config": {"retrieval": {}},
    }

    @dataclass
    class SimHit(FakeHit):
        similarity: float | None = None

    hits = [
        SimHit(chunk_id=1, document_id="doc-1", content="dense match", heading=None,
               score=0.03, vector_rank=1, keyword_rank=1, meta={}, similarity=0.87),
        SimHit(chunk_id=2, document_id="doc-1", content="keyword only", heading=None,
               score=0.01, vector_rank=None, keyword_rank=2, meta={}, similarity=None),
    ]

    async def fake_encode_one(text):
        return [0.0] * 768

    pool = MagicMock()
    pool.encode_one = fake_encode_one

    with patch("quarry.api.routes.conn") as conn_ctx, \
         patch("quarry.retrieval.search.embedder_pool.pool_for", return_value=pool), \
         patch("quarry.retrieval.search.query.retrieve", return_value=(hits, 1.0)):
        cur = MagicMock()
        cur.fetchone.return_value = idx
        conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
        r = client.post("/v1/retrieve", headers={"Authorization": "Bearer tok"},
                        json={"kb_id": "col-1", "query": "q"})

    assert r.status_code == 200, r.text
    got = [h["similarity"] for h in r.json()["hits"]]
    assert got == [0.87, None]
