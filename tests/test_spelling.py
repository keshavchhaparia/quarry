"""Correcting a question's typos: what is changed, and above all what is left alone."""
from __future__ import annotations

import types
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from quarry.retrieval import search, spelling
from test_retrieve_sql import URL, index_id  # noqa: F401  (a pytest fixture)

WORDS = {"database": 90, "message": 40, "massage": 6, "terminal": 30, "printer": 12, "quien": 9, "ratio": 19,
         "rare": 50, "battery": 4}


@pytest.fixture
def lookups(monkeypatch):
    """The index's words, and a list of the lookups made."""
    made = []

    @contextmanager
    def fake_conn():
        cur = MagicMock()

        def execute(sql, params):
            made.append(params[1])
            cur.fetchall.return_value = [{"word": w, "seen": WORDS[w]} for w in params[1] if w in WORDS]
        cur.execute = execute
        c = MagicMock()
        c.cursor.return_value.__enter__.return_value = cur
        yield c
    monkeypatch.setattr(spelling, "conn", fake_conn)
    return made


@pytest.mark.parametrize("typed, corrected", [
    ("reset the databse", "reset the database"),            # a letter lost
    ("reset the datababse", "reset the database"),          # added
    ("reset the datobase", "reset the database"),           # changed
    ("Databaes error?", "database error?"),                 # swapped with its neighbour
    ("mossage", "message"),                                 # the more common of two candidates
])
def test_one_slip_is_corrected(lookups, typed, corrected):
    assert spelling.correct("i", typed) == corrected


@pytest.mark.parametrize("typed", [
    "message the terminal",         # known words
    "dtbse",                        # more than one slip
    "rate",                         # short: too many neighbours
    "E203 prinTer PRINTR",          # names and codes
    "quién",                        # only an accent
    "batery",                       # the right word is too rare in this index to be trusted
    "समस्याएँ терминал",              # other alphabets
    "",
])
def test_left_alone(lookups, typed):
    assert spelling.correct("i", typed) == typed


def test_a_pasted_log_is_left_alone(lookups):
    log = " ".join(f"databse{x}" for x in "abcdefghijkl")
    assert spelling.correct("i", f"{log} databse") == f"{log} databse"
    assert len(lookups) == 1                                # and costs one lookup, not two


@pytest.mark.parametrize("index_setting, request_setting, expected", [
    (None, None, True), (False, None, False), (None, False, False), (False, True, True)])
def test_on_by_default_and_reported(monkeypatch, index_setting, request_setting, expected):
    monkeypatch.setattr(search, "spelling", types.SimpleNamespace(correct=lambda i, q: q.replace("databse", "database")))
    retrieval = {} if index_setting is None else {"correct_spelling": index_setting}
    cursor, pool, encoded = MagicMock(), MagicMock(), []
    cursor.fetchone.return_value = {"id": "i", "status": "ready", "embedder_name": "gte-base", "embedding_dim": 768,
                                    "config": {"retrieval": retrieval}}

    async def encode_one(text):
        encoded.append(text)
        return [0.0] * 768
    pool.encode_one = encode_one
    body = {"kb_id": "c", "query": "databse"} | ({} if request_setting is None else {"correct_spelling": request_setting})
    with patch("quarry.api.app.pool"), patch("quarry.api.app.close_pool"), \
         patch("quarry.api.routes.conn") as conn, \
         patch("quarry.retrieval.search.embedder_pool.pool_for", return_value=pool), \
         patch("quarry.retrieval.search.query.retrieve", return_value=([], 1.0)) as retrieve:
        conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cursor
        from quarry.api.app import app
        with TestClient(app) as client:
            response = client.post("/v1/retrieve", json=body, headers={"Authorization": "Bearer test-token"}).json()
    asked = "database" if expected else "databse"
    assert encoded[-1] == asked and retrieve.call_args.kwargs["query_text"] == asked      # both halves
    assert response["corrected_query"] == ("database" if expected else None)


@pytest.mark.skipif(not URL, reason="QUARRY_TEST_DATABASE_URL not set")
def test_with_the_index_words_in_postgres(index_id, monkeypatch):  # noqa: F811
    from quarry.config import settings
    from quarry.db import conn
    from quarry.ingest.pipeline import build_index_words
    monkeypatch.setenv("QUARRY_SPELLING_MIN_SEEN", "1")
    settings.cache_clear()
    assert spelling.correct(index_id, "unrelatd") == "unrelatd"          # an index with no word list yet
    with conn() as c, c.cursor() as cur:
        build_index_words(cur, index_id)
        cur.execute("SELECT word, seen FROM index_words WHERE index_id = %s", (index_id,))
        words = {r["word"]: r["seen"] for r in cur.fetchall()}
    assert words == {"exact": 1, "match": 2, "half": 1, "unrelated": 1, "zebra": 1}
    assert spelling.correct(index_id, "Unrelatd zebar?") == "unrelated zebra?"
