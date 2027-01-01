"""Choose the embedding model from the language of the documents.

The default model reads English only: questions in Hindi scored 0.59 with it and 0.94 with a
multilingual one. The multilingual model is not the default because it is a little worse in English.
"""
from __future__ import annotations

from ..adapters.base import EMBEDDERS
from ..config import settings

# English text is at least 19% words like "the", "of" and "is" on every English set of the benchmark, code
# and product lists included. Seven sets in other languages have 4% at most.
ENGLISH = 0.10
SAMPLED_DOCUMENTS, SAMPLED_CHARACTERS = 50, 4000


def choose_embedder(cur, name: str, texts: list[str]) -> str:
    """`name`, or the multilingual model if `name` reads only English and the texts are not English."""
    other = settings().multilingual_embedder
    if other and getattr(EMBEDDERS[name], "english_only", False) and not is_english(cur, texts):
        return other
    return name


def sampled(documents: list) -> list:
    """Documents spread evenly over the knowledge base."""
    return documents[::max(1, len(documents) // SAMPLED_DOCUMENTS)]


def is_english(cur, texts: list[str]) -> bool:
    """Counts English function words, as Postgres lists them. Text without any words passes as English."""
    text = " ".join(t[:SAMPLED_CHARACTERS] for t in texts).replace("\x00", "")
    cur.execute("SELECT avg((ts_lexize('english_stem', word) = '{}')::int) AS share "
                "FROM regexp_split_to_table(lower(%s), '[^[:alpha:]]+') AS word WHERE word <> ''", (text,))
    share = cur.fetchone()["share"]
    return share is None or share >= ENGLISH
