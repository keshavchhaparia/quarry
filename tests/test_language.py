"""Documents that are not in English get the multilingual model (ingest/language.py)."""
from __future__ import annotations

import os

import pytest

from quarry.adapters import embedders  # noqa: F401  (registers them)
from quarry.ingest import language
from quarry.schemas import IndexConfig

URL = os.environ.get("QUARRY_TEST_DATABASE_URL", "")
needs_postgres = pytest.mark.skipif(not URL, reason="QUARRY_TEST_DATABASE_URL not set")

TEXTS = {
    "en": "To reset the terminal, hold the power button for ten seconds. It is then ready to use.",
    "code": "def add(a, b):\n    \"\"\"Return the sum of a and b, or None if it is not a number.\"\"\"\n    return a + b",
    "de": "Halten Sie die Taste zehn Sekunden lang gedrückt, um das Gerät zurückzusetzen. Es ist dann bereit.",
    "it": "Per ripristinare il terminale, tenere premuto il pulsante per dieci secondi. Poi si riavvia da solo.",
    "hi": "टर्मिनल को रीसेट करने के लिए पावर बटन को दस सेकंड तक दबाए रखें।",
    "ja": "端末をリセットするには、電源ボタンを10秒間押し続けてください。",
}


@pytest.fixture
def cursor():
    import psycopg
    from psycopg.rows import dict_row
    with psycopg.connect(URL, row_factory=dict_row) as c, c.cursor() as cur:
        yield cur


@needs_postgres
@pytest.mark.parametrize("name", TEXTS)
def test_english_is_recognised(cursor, name):
    assert language.is_english(cursor, [TEXTS[name]]) == (name in ("en", "code"))


@needs_postgres
def test_text_without_words_keeps_the_default(cursor):
    assert language.is_english(cursor, ["| 12 | 40.5 |", ""]) and language.is_english(cursor, [])


@pytest.mark.parametrize("default, english, expected", [
    ("granite-small", True, "granite-small"), ("granite-small", False, "granite-multilingual"),
    ("qwen3-0.6b", False, "qwen3-0.6b")])           # it reads other languages already
def test_which_embedder(monkeypatch, default, english, expected):
    monkeypatch.setattr(language, "is_english", lambda cur, texts: english)
    assert language.choose_embedder(None, default, ["text"]) == expected


def test_a_named_embedder_is_never_replaced():
    assert IndexConfig().embedder["by_language"] is True
    assert "by_language" not in IndexConfig(embedder={"name": "granite-small"}).embedder


def test_the_sample_covers_the_whole_knowledge_base():
    picked = language.sampled(list(range(1000)))
    assert len(picked) == 50 and picked[-1] == 980 and language.sampled([1, 2]) == [1, 2]
