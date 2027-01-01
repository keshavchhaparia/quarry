"""The words of a document's file name are searchable, in every one of its chunks."""
from __future__ import annotations

import json

import pytest

from tests.test_retrieve_sql import URL, _add, _retrieve, _unit, index_id  # noqa: F401  (index_id is a fixture)

pytestmark = pytest.mark.skipif(not URL, reason="QUARRY_TEST_DATABASE_URL not set")


def _name(content: str, filename: str) -> None:
    from quarry.db import conn
    with conn() as c, c.cursor() as cur:
        cur.execute("UPDATE chunks SET meta = %s WHERE content = %s", (json.dumps({"filename": filename}), content))
        c.commit()


def _rebuild(index) -> None:
    from quarry.db import conn
    from quarry.ingest.pipeline import build_index_words, build_keyword_postings
    with conn() as c, c.cursor() as cur:
        build_keyword_postings(cur, index)
        build_index_words(cur, index)
        c.commit()


@pytest.mark.parametrize("filename, words", [
    ("acme-corp_2019.pdf", "acme corp 2019"),
    ("Annual Report (final).docx", "Annual Report final "),
    ("Übersicht_Köln.pdf", "Übersicht Köln"),
    ("notes", "notes"),
    ("00123.pdf", ""),                  # a number and nothing else is not a name
    (None, ""),
])
def test_the_words_of_a_file_name(index_id, filename, words):  # noqa: F811
    from quarry.db import conn
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT file_name_words(%s) AS words", (filename,))
        assert cur.fetchone()["words"] == words


def test_the_report_of_the_company_in_the_question_comes_first(index_id):  # noqa: F811
    _add(index_id, "total receivables of the group", _unit(5))
    _add(index_id, "total receivables of the firm", _unit(6))
    _name("total receivables of the group", "globex-inc_2019.pdf")
    _name("total receivables of the firm", "initech-plc_2019.pdf")
    _rebuild(index_id)
    for company, answer in (("Globex", "group"), ("Initech", "firm")):
        assert _retrieve(index_id, k=5, q=f"total receivables {company}")[0].content.endswith(answer)


def _postings(index) -> dict:
    from quarry.db import conn
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT term, scores FROM keyword_postings WHERE index_id = %s", (index,))
        return {r["term"]: r["scores"] for r in cur.fetchall()}


def test_a_word_the_text_has_is_not_counted_again(index_id):  # noqa: F811
    _name("unrelated zebra", "zebra.pdf")
    before = _postings(index_id)
    _rebuild(index_id)
    assert _postings(index_id) == before


def test_a_name_is_not_taken_for_a_typo(index_id, monkeypatch):  # noqa: F811
    from quarry.config import settings
    from quarry.retrieval import spelling
    monkeypatch.setenv("QUARRY_SPELLING_MIN_SEEN", "1")
    settings.cache_clear()
    _name("exact match", "zebro.pdf")
    _rebuild(index_id)
    assert spelling.correct(index_id, "zebro") == "zebro"      # and not "zebra"
