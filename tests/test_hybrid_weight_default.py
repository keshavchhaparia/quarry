"""Both endpoints must resolve the keyword weight the same way: stored value, else 0.25.

An index saved without a weight used to get 0.5, twice the documented default.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ENDPOINTS = {
    "retrieve": ("quarry.api.routes", "/v1/retrieve"),
    "answer": ("quarry.api.answer", "/answer?t=secret"),
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "tok")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "secret")
    monkeypatch.setenv("QUARRY_EMBED_WARM_ON_BOOT", "false")
    from quarry.config import settings
    settings.cache_clear()
    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"):
        from quarry.api.app import app
        with TestClient(app) as c:
            yield c
    settings.cache_clear()


def _weight_used(client, endpoint, retrieval_config, **body):
    module, url = ENDPOINTS[endpoint]
    index = {"id": "idx-1", "status": "ready", "embedder_name": "gte-base",
             "embedding_dim": 768, "config": {"retrieval": retrieval_config}}
    embedder = MagicMock(encode_one=AsyncMock(return_value=[0.0] * 768))
    with patch(f"{module}.conn") as conn, \
         patch("quarry.retrieval.search.embedder_pool.pool_for", return_value=embedder), \
         patch("quarry.retrieval.search.query.retrieve", return_value=([], 1.0)) as retrieve:
        cursor = conn.return_value.__enter__.return_value.cursor.return_value
        cursor.__enter__.return_value.fetchone.return_value = index
        r = client.post(url, headers={"Authorization": "Bearer tok"},
                        json={"kb_id": "col-1", "query": "q", **body})
    assert r.status_code == 200, r.text
    return retrieve.call_args.kwargs["hybrid_weight"]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("config, expected", [
    ({}, 0.25),
    ({"hybrid_weight": 0.0}, 0.0),      # 0 means "keywords off", not "use the default"
    ({"hybrid_weight": 0.5}, 0.5),
])
def test_weight_from_index_config(client, endpoint, config, expected):
    assert _weight_used(client, endpoint, config) == expected


def test_request_weight_wins_over_the_default(client):
    assert _weight_used(client, "retrieve", {}, hybrid_weight=0.0) == 0.0


def test_new_indexes_store_the_same_default():
    from quarry.schemas import IndexConfig
    assert IndexConfig().retrieval["hybrid_weight"] == 0.25
