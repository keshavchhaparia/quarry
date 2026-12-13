"""Bearer auth on /v1 routes."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "good-token")
    monkeypatch.setenv("QUARRY_EMBED_WARM_ON_BOOT", "false")
    from quarry.config import settings
    settings.cache_clear()

    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"), \
         patch("quarry.api.app._db_ok", return_value=(True, None)), \
         patch("quarry.api.app._probe_embedder", return_value=(True, None)):
        from quarry.api.app import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c
    settings.cache_clear()


def test_v1_rejects_missing_bearer(client):
    r = client.get("/v1/collections")
    assert r.status_code == 401


def test_v1_rejects_bad_bearer(client):
    r = client.get("/v1/collections", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_v1_accepts_good_bearer(client):
    with patch("quarry.api.routes.conn") as conn_ctx:
        cur = MagicMock()
        cur.fetchall.return_value = []
        conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
        r = client.get("/v1/collections", headers={"Authorization": "Bearer good-token"})
    assert r.status_code == 200
    assert r.json() == []
