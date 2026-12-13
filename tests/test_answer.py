"""/answer: payload extraction from custom-action calls, and the token gate."""
from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from quarry.api.answer import _dig, _QUERY_KEYS, _KB_KEYS


def test_dig_root_query():
    assert _dig({"query": "hello", "kb_id": "x"}, _QUERY_KEYS) == "hello"


def test_dig_nested_args():
    payload = {"args": {"question": "nested q", "kb_id": "kb-1"}}
    assert _dig(payload, _QUERY_KEYS) == "nested q"
    assert _dig(payload, _KB_KEYS) == "kb-1"


def test_dig_empty():
    assert _dig({}, _QUERY_KEYS) is None


def test_answer_rejects_bad_token_when_configured(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "secret")
    monkeypatch.setenv("QUARRY_API_TOKENS", "tok")
    monkeypatch.setenv("QUARRY_EMBED_WARM_ON_BOOT", "false")
    from quarry.config import settings
    settings.cache_clear()

    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"):
        from quarry.api.app import app
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/answer", json={"query": "hi", "kb_id": "k"})
            assert r.status_code == 200
            assert "not accessible" in r.json()["context"].lower()
    settings.cache_clear()


def test_answer_accepts_good_token_reaches_kb_lookup(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "test")
    monkeypatch.setenv("QUARRY_PROFILE", "local")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "secret")
    monkeypatch.setenv("QUARRY_API_TOKENS", "tok")
    monkeypatch.setenv("QUARRY_EMBED_WARM_ON_BOOT", "false")
    from quarry.config import settings
    settings.cache_clear()

    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"), \
         patch("quarry.api.answer.conn") as conn_ctx:
        cur = conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value = None  # no ready index
        from quarry.api.app import app
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/answer?t=secret", json={"query": "hi", "kb_id": "k"})
            assert r.status_code == 200
            ctx = r.json()["context"].lower()
            assert "not accessible" not in ctx
            assert "no information" in ctx or "knowledge base" in ctx
    settings.cache_clear()
