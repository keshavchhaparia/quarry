"""Large indexes get their own ANN index, and only a plain question uses it."""
from __future__ import annotations

import numpy as np
import psycopg
import pytest

from quarry.config import settings
from quarry.ingest.ann import ann_index_name, build_ann_index, drop_ann_index
from tests.test_retrieve_sql import DIM, URL, _lit, _retrieve, index_id, pytestmark  # noqa: F401

CHUNKS = 8000            # enough for Postgres to prefer the ANN index over a scan


def _vectors(n):
    v = np.random.default_rng(0).normal(size=(n, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def large_index(index_id, monkeypatch):  # noqa: F811
    monkeypatch.setenv("QUARRY_ANN_MIN_CHUNKS", str(CHUNKS))
    monkeypatch.setenv("QUARRY_ANN_BUILD_MEMORY", "64MB")
    settings.cache_clear()
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("SET search_path TO quarry, public")
        with c.cursor() as cur:
            cur.execute("INSERT INTO chunks (index_id, document_id, content, meta) "
                        "SELECT index_id, document_id, 'filler ' || n, "
                        "       jsonb_build_object('rare', (n = %s)::text) "
                        "FROM (SELECT * FROM chunks WHERE index_id = %s LIMIT 1) c, generate_series(1, %s) n "
                        "RETURNING id", (CHUNKS, index_id, CHUNKS))
            ids = [r[0] for r in cur.fetchall()]
            with cur.copy(f"COPY chunk_vectors_{DIM} (chunk_id, index_id, embedding) FROM STDIN") as copy:
                for cid, v in zip(ids, _vectors(CHUNKS)):
                    copy.write_row((cid, index_id, _lit(v)))
        c.execute(f"ANALYZE chunk_vectors_{DIM}")
    yield index_id
    drop_ann_index(index_id)


def _flag(index_id):  # noqa: F811
    with psycopg.connect(URL) as c:
        return c.execute("SELECT ann_index FROM quarry.indexes WHERE id = %s", (index_id,)).fetchone()[0]


def test_built_above_the_threshold_and_used(large_index):
    from quarry.retrieval.query import explain
    exact = _retrieve(large_index, k=2, hybrid_weight=0.0)
    assert build_ann_index(large_index, DIM, CHUNKS) and _flag(large_index)
    plan = "\n".join(explain(large_index, DIM, "match", np.eye(1, DIM)[0], ann=True))
    assert ann_index_name(large_index) in plan
    approximate = _retrieve(large_index, k=2, hybrid_weight=0.0, ann=True)
    assert [h.content for h in approximate] == [h.content for h in exact] == ["exact match", "half match"]
    assert [h.similarity for h in approximate] == pytest.approx([h.similarity for h in exact], abs=1e-3)

    # A filter that leaves one row must still find it.
    hits = _retrieve(large_index, k=5, hybrid_weight=0.0, metadata_filter={"rare": "true"}, ann=True)
    assert [h.content for h in hits] == [f"filler {CHUNKS}"]

    drop_ann_index(large_index)
    assert not _flag(large_index)


def test_vectors_are_shuffled_and_none_is_lost(large_index):
    def stored():
        with psycopg.connect(URL) as c:
            return [r[0] for r in c.execute(f"SELECT chunk_id FROM quarry.chunk_vectors_{DIM} WHERE index_id = %s "
                                            "ORDER BY ctid", (large_index,))]
    before = stored()
    assert build_ann_index(large_index, DIM, CHUNKS)
    after = stored()
    assert sorted(after) == sorted(before)
    neighbours = np.mean(np.abs(np.diff(after)) == 1)       # chunks of one document, still side by side
    assert neighbours < 0.01 < np.mean(np.abs(np.diff(before)) == 1)


def test_not_built_below_the_threshold(index_id):  # noqa: F811
    assert not build_ann_index(index_id, DIM, vectors=3)
    assert not _flag(index_id)


def test_a_failed_build_leaves_exact_search(index_id, monkeypatch):  # noqa: F811
    monkeypatch.setenv("QUARRY_ANN_MIN_CHUNKS", "1")
    monkeypatch.setenv("QUARRY_ANN_BUILD_MEMORY", "nonsense")
    settings.cache_clear()
    assert not build_ann_index(index_id, DIM, vectors=3)
    assert not _flag(index_id)
