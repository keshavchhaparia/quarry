"""Table rows get vectors of their own (ingest/table_rows.py)."""
from __future__ import annotations

import time

import numpy as np
import psycopg
import pytest

from quarry.ingest.table_rows import row_texts
from quarry.retrieval.query import ROW_HANDICAP
from tests.test_retrieve_sql import DIM, URL, _lit, _retrieve, _unit, index_id  # noqa: F401
from tests.test_retrieve_sql import pytestmark as needs_database

MARKDOWN = """Income taxes were as follows:

|                          | 2019     | 2018  |
|--------------------------|----------|-------|
|                          | $ million | $ million |
| Federal:                 |          |       |
| Deferred tax assets, net | $1,204.5 | (219) |
| Total                    | 3.1      | -     |
"""


def test_a_row_is_its_name_and_the_headings_without_amounts():
    assert row_texts(MARKDOWN) == ["Federal: Deferred tax assets, net\n2019 2018 $ million $ million",
                                   "Federal: Total\n2019 2018 $ million $ million"]


def test_words_in_other_columns_are_kept():
    table = "| Code | Meaning | Retry |\n|---|---|---|\n| 404 | Not found \\| gone | no |\n| E12 | Paper jam | yes |"
    assert row_texts(table) == ["404 Not found \\| gone no\nCode Meaning Retry", "E12 Paper jam yes\nCode Meaning Retry"]


def test_doclings_sentences_give_the_same_rows():
    content = ("Our taxes were:\nDeferred tax assets, net, 2019 = $1,204.5. Deferred tax assets, net, 2018 = (219). "
               "Total, 2019 = 3.1. Total, 2018 = -")
    assert row_texts(content) == ["Deferred tax assets, net\n2019 2018", "Total\n2019 2018"]


@pytest.mark.parametrize("content", [
    "", "Plain prose, with a comma.", "x, y = 1, 2\na, b = f(x)", "| just | one |", "a | b | c\nd | e | f",
    "Mortality fell (95% CI, P = 0.01; OR = 2.3; n = 40; RR = 1.1).",
    "| Name | Value |\n|---|---|",
    # tables of contents
    "| Contents | |\n|---|---|\n| Battery ........ | 9 |\n| Replacing the battery | 22 |",
    "Battery ........, Page = 9. Replacing the battery, Page = 22. Printer, Page = 23",
])
def test_text_without_a_table_has_no_rows(content):
    assert row_texts(content) == []


def test_a_very_long_line_is_fast():
    started = time.perf_counter()
    row_texts("word, " * 200_000)
    row_texts("a, b " * 100_000 + " = 1. c, d = 2. e, f = 3")
    assert time.perf_counter() - started < 2


@pytest.fixture
def with_row_vectors(index_id):  # noqa: F811
    """The zebra chunk is a table with many rows, all nearer to the question than any other chunk."""
    with psycopg.connect(URL, autocommit=True) as c:
        zebra = c.execute("SELECT id FROM quarry.chunks WHERE index_id = %s AND content LIKE '%%zebra'",
                          (index_id,)).fetchone()[0]
        for part in range(1, 41):
            vector = np.zeros(DIM, dtype=np.float32)
            vector[[0, 100 + part]] = 1.0, 0.01 * part
            c.execute(f"INSERT INTO quarry.chunk_vectors_{DIM} (chunk_id, index_id, part, embedding) "
                      "VALUES (%s, %s, %s, %s::vector)", (zebra, index_id, part, _lit(vector / np.linalg.norm(vector))))
    return index_id


@needs_database
def test_a_chunk_counts_once_by_its_nearest_vector(with_row_vectors):
    hits = _retrieve(with_row_vectors, k=3, hybrid_weight=0.0)
    assert [h.content for h in hits] == ["exact match", "unrelated zebra", "half match"]
    assert hits[1].similarity == pytest.approx(1 - ROW_HANDICAP, abs=1e-4)
    assert [h.vector_rank for h in hits] == [1, 2, 3]


@needs_database
def test_the_diversity_pass_sees_each_chunk_once(with_row_vectors):
    hits = _retrieve(with_row_vectors, k=3, hybrid_weight=0.0, mmr_lambda=0.5)
    assert sorted(h.content for h in hits) == ["exact match", "half match", "unrelated zebra"]


@needs_database
def test_the_migration_can_run_again_and_keeps_old_vectors(index_id):  # noqa: F811
    from pathlib import Path
    sql = (Path(__file__).parent.parent / "migrations/008_table_row_vectors.sql").read_text()
    with psycopg.connect(URL, autocommit=True) as c:
        before = c.execute(f"SELECT count(*) FROM quarry.chunk_vectors_{DIM}").fetchone()
        # the table as versions before this one left it
        c.execute(f"ALTER TABLE quarry.chunk_vectors_{DIM} DROP CONSTRAINT chunk_vectors_{DIM}_pkey, "
                  "DROP COLUMN part, ADD PRIMARY KEY (chunk_id)")
        c.execute(sql)
        c.execute(sql)
        assert c.execute(f"SELECT count(*), max(part) FROM quarry.chunk_vectors_{DIM}").fetchone() == (*before, 0)
    assert len(_retrieve(index_id, k=3)) == 3
