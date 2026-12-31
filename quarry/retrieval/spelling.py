"""Correct misspelt words in a question, using the words of the index it is asked against.

A typo hurts both halves of the search: the keyword half cannot match the word at all, and the
embedder sees pieces of nonsense. The index's own words are the best dictionary there is, because
they include its product names, and a correction to a word no document has would not help anyway.

It is careful, because a wrong correction is worse than none. A word is changed only if no document
has it and one slip (a letter lost, added, changed, or swapped with its neighbour) turns it into a
word they use `spelling_min_seen` times. Left alone are:
  - short words, which have too many neighbours
  - words with capitals inside, which are names or codes
  - words that differ only by an accent, which is a way of typing and not a mistake
  - words outside the Latin alphabet
"""
from __future__ import annotations

import re
import string
import unicodedata

from ..config import settings
from ..db import conn

WORD = re.compile(r"[^\W\d_]+")
# A question with more unknown words than this is a pasted log or another language, not typos.
MAX_UNKNOWN = 10


def plain(word: str) -> str:
    """The word without accents."""
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def one_slip_away(word: str) -> set[str]:
    letters = set(string.ascii_lowercase) | set(word)
    cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return ({a + b[1:] for a, b in cuts if b}
            | {a + b[1] + b[0] + b[2:] for a, b in cuts if len(b) > 1}
            | {a + x + b[1:] for a, b in cuts if b for x in letters}
            | {a + x + b for a, b in cuts for x in letters}) - {word}


def _might_be_misspelt(written: str) -> bool:
    return (len(written) >= settings().spelling_min_length and written[1:] == written[1:].lower()
            and plain(written).isascii())


def _seen(cur, index_id: str, words) -> dict[str, int]:
    cur.execute("SELECT word, seen FROM index_words WHERE index_id = %s AND word = ANY(%s)", (index_id, list(words)))
    return {row["word"]: row["seen"] for row in cur.fetchall()}


def correct(index_id: str, question: str) -> str:
    """The question with its misspelt words corrected. Usually the question itself."""
    suspects = {w.lower() for w in WORD.findall(question) if _might_be_misspelt(w)}
    if not suspects:
        return question
    with conn() as c, c.cursor() as cur:
        unknown = suspects - _seen(cur, index_id, suspects).keys()
        if not unknown or len(unknown) > MAX_UNKNOWN:
            return question
        nearby = {word: {w for w in one_slip_away(word) if plain(w) != plain(word)} for word in unknown}
        seen = _seen(cur, index_id, set().union(*nearby.values()))
    common = {word: count for word, count in seen.items() if count >= settings().spelling_min_seen}
    corrections = {word: max(near & common.keys(), key=lambda w: (common[w], w))
                   for word, near in nearby.items() if near & common.keys()}

    def fix(match):
        written = match.group()
        return corrections.get(written.lower(), written) if _might_be_misspelt(written) else written
    return WORD.sub(fix, question)
