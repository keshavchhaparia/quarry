"""The retrieval SQL against a real Postgres + pgvector.

Skipped unless QUARRY_TEST_DATABASE_URL is set, and refuses any non-local host: the
developer .env points QUARRY_DATABASE_URL at production, and this test writes rows.

    docker run -d --rm --name quarry-pg -e POSTGRES_PASSWORD=test -e POSTGRES_DB=quarry \
        -p 127.0.0.1:55499:5432 pgvector/pgvector:pg16
    QUARRY_TEST_DATABASE_URL=postgresql://postgres:test@127.0.0.1:55499/quarry pytest
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest

URL = os.environ.get("QUARRY_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="QUARRY_TEST_DATABASE_URL not set")

DIM = 768


def _unit(*axes: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[list(axes)] = 1.0
    return v / np.linalg.norm(v)


def _lit(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _score_keywords(index_id: str) -> None:
    from quarry.db import conn
    from quarry.ingest.pipeline import build_keyword_postings
    with conn() as c, c.cursor() as cur:
        build_keyword_postings(cur, index_id)
        c.commit()


@pytest.fixture
def index_id(monkeypatch):
    assert urlparse(URL).hostname in ("localhost", "127.0.0.1", "::1"), \
        "QUARRY_TEST_DATABASE_URL must point at a local database"
    monkeypatch.setenv("QUARRY_DATABASE_URL", URL)

    import psycopg
    from quarry import db
    from quarry.config import settings

    settings.cache_clear()
    db.close_pool()

    migrations = Path(__file__).resolve().parent.parent / "migrations"
    with psycopg.connect(URL, autocommit=True) as c:
        for sql in sorted(migrations.glob("*.sql")):
            c.execute(sql.read_text())

        col, doc, idx = (str(uuid.uuid4()) for _ in range(3))
        c.execute("SET search_path TO quarry, public")
        c.execute("INSERT INTO collections (id, name, slug) VALUES (%s, 't', %s)", (col, col))
        c.execute("INSERT INTO documents (id, collection_id, filename, sha256, storage_uri) "
                  "VALUES (%s, %s, 'd', %s, 'x')", (doc, col, doc))
        c.execute("INSERT INTO indexes (id, collection_id, config, config_hash, embedder_name, "
                  "embedding_dim, status) VALUES (%s, %s, '{}', %s, 'test', %s, 'ready')",
                  (idx, col, idx, DIM))
        # The query vector is axis 0, so each chunk's cosine is known exactly.
        rows = [
            ("exact match", _unit(0)),                   # similarity 1.0
            ("half match", _unit(0, 1)),                 # similarity ~0.7071
            ("unrelated zebra", _unit(2)),               # similarity 0.0, keyword hit
        ]
        for content, vec in rows:
            cid = c.execute("INSERT INTO chunks (index_id, document_id, content) "
                            "VALUES (%s, %s, %s) RETURNING id",
                            (idx, doc, content)).fetchone()[0]
            c.execute(f"INSERT INTO chunk_vectors_{DIM} (chunk_id, index_id, embedding) "
                      "VALUES (%s, %s, %s::vector)", (cid, idx, _lit(vec)))
    _score_keywords(idx)
    yield idx

    db.close_pool()
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("DELETE FROM quarry.indexes WHERE id = %s", (idx,))
    settings.cache_clear()


def _retrieve(index_id: str, **kw):
    from quarry.retrieval import query as qmod
    return qmod.retrieve(index_id=index_id, embedding_dim=DIM, query_text=kw.pop("q", "match"),
                         query_vector=_unit(0), expand_parents=False, **kw)[0]


def test_similarity_is_the_dense_cosine(index_id):
    hits = _retrieve(index_id, k=3, hybrid_weight=0.0)
    by_content = {h.content: h.similarity for h in hits}
    assert by_content["exact match"] == pytest.approx(1.0, abs=1e-4)
    assert by_content["half match"] == pytest.approx(0.7071, abs=1e-3)
    assert by_content["unrelated zebra"] == pytest.approx(0.0, abs=1e-4)


def test_dense_scores_run_from_best_to_weakest_candidate(index_id):
    hits = _retrieve(index_id, k=3, hybrid_weight=0.0)
    assert [h.vector_rank for h in hits] == [1, 2, 3]
    assert [h.score for h in hits] == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)


def test_keywords_count_by_how_much_of_the_question_they_match(index_id):
    # "zebra" is all of the first question but only part of the second, so it adds less there.
    _add(index_id, "stripes grazing savanna", _unit(5))
    def score_of_zebra(question):
        return next(h.score for h in _retrieve(index_id, k=10, q=question) if h.content == "unrelated zebra")
    assert score_of_zebra("zebra") == pytest.approx(1.0)
    assert 0 < score_of_zebra("zebra stripes grazing savanna") < 0.5


def test_words_that_stand_together_count_more(index_id):
    apart, together = "code for the printer when an error shows", "shows the printer for when an error code"
    for n, text in enumerate((apart, together)):
        _add(index_id, text, _unit(5 + n))
    scores = {h.content: h.score for h in _retrieve(index_id, k=10, q="error code")}
    assert scores[together] > scores[apart]
    # a stop word in between, in the question or the text, does not part them
    scores = {h.content: h.score for h in _retrieve(index_id, k=10, q="an error in the code")}
    assert scores[together] > scores[apart]
    # and with keywords off, pairs are off too
    assert {h.score for h in _retrieve(index_id, k=10, q="error code", hybrid_weight=0.0)
            if h.content in (apart, together)} == {0.0}


@pytest.mark.parametrize("question", [
    "it's the O'Brien's file", r"open C:\\temp\\new now", "a & b | !c <-> (d):*", "'; DROP TABLE chunks; --", "the", "", "zebra zebra",
    "see http://example.com/a/b?c=d and mail me@example.com about state-of-the-art v1.2.3"])
def test_any_question_is_safe(index_id, question):
    assert len(_retrieve(index_id, k=3, q=question)) == 3
    assert _retrieve(index_id, k=3, q=question, mmr_lambda=0.5)


def test_keyword_only_hit_has_no_similarity(index_id):
    # candidates=1 keeps only the exact match in the dense set; "zebra" arrives by
    # keyword alone and never had a distance computed.
    hits = _retrieve(index_id, k=3, candidates=1, hybrid_weight=1.0, q="zebra")
    by_content = {h.content: h for h in hits}
    assert by_content["unrelated zebra"].vector_rank is None
    assert by_content["unrelated zebra"].similarity is None
    assert by_content["exact match"].similarity == pytest.approx(1.0, abs=1e-4)


def test_mmr_path_carries_similarity(index_id):
    hits = _retrieve(index_id, k=2, mmr_lambda=0.5, hybrid_weight=0.0)
    assert hits and all(h.similarity is not None for h in hits)


def _add(index_id: str, content: str, vec, meta: str = "{}") -> int:
    """One more chunk in the test index; `vec=None` stores a parent, which has no vector."""
    import psycopg
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("SET search_path TO quarry, public")
        cid = c.execute("INSERT INTO chunks (index_id, document_id, content, meta) "
                        "SELECT index_id, document_id, %s, %s FROM chunks WHERE index_id = %s LIMIT 1 "
                        "RETURNING id", (content, meta, index_id)).fetchone()[0]
        if vec is not None:
            c.execute(f"INSERT INTO chunk_vectors_{DIM} (chunk_id, index_id, embedding) "
                      "VALUES (%s, %s, %s::vector)", (cid, index_id, _lit(vec)))
    _score_keywords(index_id)
    return cid


def test_metadata_filter_applies_to_both_arms(index_id):
    _add(index_id, "zebra manual", _unit(3), '{"lang": "en"}')
    hits = _retrieve(index_id, k=10, hybrid_weight=1.0, q="zebra",
                     metadata_filter={"lang": "en"})
    assert [h.content for h in hits] == ["zebra manual"]
    assert (hits[0].vector_rank, hits[0].keyword_rank) == (1, 1)


def test_parent_chunks_are_never_ranked(index_id):
    import psycopg
    parent = _add(index_id, "zebra zebra zebra parent", None)
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("UPDATE quarry.chunks SET parent_id = %s WHERE index_id = %s AND id <> %s",
                  (parent, index_id, parent))
    _score_keywords(index_id)
    hits = _retrieve(index_id, k=10, hybrid_weight=1.0, q="zebra")
    assert "zebra zebra zebra parent" not in [h.content for h in hits]


def test_a_rare_word_beats_a_repeated_common_one(index_id):
    for i in range(6):
        _add(index_id, f"page page page page number {i}", _unit(10 + i))
    _add(index_id, "error 404 on this page", _unit(20))
    hits = _retrieve(index_id, k=10, hybrid_weight=1.0, q="404 page")
    assert next(h for h in hits if h.keyword_rank == 1).content == "error 404 on this page"


def test_keyword_scores_match_bm25(index_id):
    import math

    from quarry.db import conn
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT scores FROM keyword_postings WHERE index_id = %s AND term = 'zebra'", (index_id,))
        scores = cur.fetchone()["scores"]
    # three chunks of two words each, "zebra" once in one of them: length equals the mean
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    assert scores == pytest.approx([idf * 2.5 / (1 + 1.5)])


def test_words_outside_ascii_are_searchable(index_id):
    _add(index_id, "restablecer la contraseña", _unit(5))
    _add(index_id, "पासवर्ड बदलें", _unit(6))
    for q in ("contraseña", "पासवर्ड"):
        top = next(h for h in _retrieve(index_id, k=10, hybrid_weight=1.0, q=q) if h.keyword_rank == 1)
        assert q in top.content


def test_common_words_keep_only_their_best_chunks(index_id, monkeypatch):
    from quarry.config import settings
    from quarry.db import conn
    monkeypatch.setenv("QUARRY_KEYWORD_MAX_POSTINGS", "2")
    settings.cache_clear()
    for i in range(4):
        _add(index_id, "invoice " * (i + 1) + "x" * i, _unit(30 + i))
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT chunk_ids, scores FROM keyword_postings WHERE index_id = %s "
                    "AND term = 'invoic'", (index_id,))
        row = cur.fetchone()
    assert len(row["chunk_ids"]) == 2 and row["scores"] == sorted(row["scores"], reverse=True)


def test_backfill_covers_old_indexes_once(index_id):
    import psycopg

    from quarry.ingest.pipeline import backfill_keywords
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("DELETE FROM quarry.keyword_postings WHERE index_id = %s", (index_id,))
        c.execute("UPDATE quarry.indexes SET chunk_count = 3 WHERE id = %s", (index_id,))
    assert backfill_keywords() >= 1
    assert backfill_keywords() == 0
    assert _retrieve(index_id, k=3, hybrid_weight=1.0, q="zebra")


def test_two_services_can_migrate_at_once(index_id):
    """They start together on every deploy. Separate processes, because each has its own connections."""
    import subprocess
    import sys

    import psycopg
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("DROP TABLE IF EXISTS quarry.migrations")
    command = [sys.executable, "-m", "quarry.cli", "migrate"]
    env = {**os.environ, "QUARRY_DATABASE_URL": URL, "QUARRY_ENV": "local"}
    root = Path(__file__).parent.parent
    both = [subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    output = [p.communicate(timeout=60)[0] for p in both]
    assert [p.returncode for p in both] == [0, 0]
    files = len(list((root / "migrations").glob("*.sql")))
    assert sorted(text.count("applying") for text in output) == [0, files]


def test_vectors_are_stored_in_the_row(index_id):
    import psycopg
    with psycopg.connect(URL) as c:
        storage = c.execute("SELECT attstorage FROM pg_attribute WHERE attname = 'embedding' "
                            f"AND attrelid = 'quarry.chunk_vectors_{DIM}'::regclass").fetchone()[0]
    assert storage in ("p", b"p")


def test_a_tables_amounts_do_not_make_it_look_long(index_id):
    amounts = " ".join(f"{n},{n}" for n in range(100, 160))
    words = " ".join(f"filler{n}" for n in range(120))
    _add(index_id, f"turnover {amounts}", _unit(5))
    _add(index_id, f"turnover {words}", _unit(6))
    scores = {h.content[:12]: h.score for h in _retrieve(index_id, k=10, q="turnover")}
    assert scores["turnover 100"] > scores["turnover fil"]
    found = next(h for h in _retrieve(index_id, k=10, q="150") if h.content.startswith("turnover 100"))
    assert found.keyword_rank == 1                      # numbers are still searchable


def test_a_rows_whole_name_counts_more_in_a_table(index_id):
    # Both chunks hold the pair; only one is mostly numbers.
    prose = "deferred tax " + " ".join(f"filler{n}" for n in range(40))
    table = "deferred tax " + " ".join(str(n) for n in range(100, 140))
    for n, text in enumerate((prose, table)):
        _add(index_id, text, _unit(5 + n))

    def gain_from_the_pair(start):
        together, apart = ({h.content: h.score for h in _retrieve(index_id, k=10, q=q)} for q in ("deferred tax", "tax deferred"))
        return next(together[c] - apart[c] for c in together if c.startswith(start))
    assert gain_from_the_pair("deferred tax 100") > 3 * gain_from_the_pair("deferred tax filler") > 0
