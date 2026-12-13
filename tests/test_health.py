"""Health/ready return non-2xx when role-required deps are down."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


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


def test_live_always_200(client):
    assert client.get("/live").status_code == 200


def test_health_503_when_db_down(client):
    with patch("quarry.api.app._db_ok", return_value=(False, "boom")):
        r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"
    assert r.json()["database"] is False


def test_ready_ok_when_deps_up(client):
    with patch("quarry.api.app._db_ok", return_value=(True, None)), \
         patch("quarry.api.app._probe_embedder", return_value=(True, None)):
        r = client.get("/ready")
    assert r.status_code == 200
