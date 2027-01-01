"""Find the separate questions in one message, so each can be searched.

"How do I reset it? Also, what does E6 mean?" has one vector that lies between two topics, and the
second question often finds nothing. Searching the message and each question, and taking their
results in turn, found a right document for both far more often (experiments/benchmark/double.py).

It is careful, because most messages hold one question with a description around it, and pieces of
those search badly. A message is split only when:
  - every part starts like a question, with the words of English questions
  - the parts make up most of the message
  - no later part leans on an earlier one ("and how do I use it?")
  - the parts do not ask the same thing in other words
"""
from __future__ import annotations

import re

SHORTEST = 3            # words in a question
MOST = 4                # questions; more is a list or a form
COVERED = 0.6           # of the message's words. At 0 it cost long forum posts 0.02 nDCG@10 and more
SAME = 0.8              # of the shorter question's words also in the other: a repeat

_ASKS = (r"how|what|what's|why|when|where|who|which|can (?:i|you|we)|could (?:i|you|we)|do (?:i|you|we)|does it|"
         r"is there|are there|is it|should (?:i|we)|tell me|explain")
_ALSO_ASKS = r"can|could|do|does|did|is|are|was|were|will|would|should|has|have|may"
_STARTS = re.compile(rf"(?:{_ASKS}|{_ALSO_ASKS})\b", re.I)
_SENTENCE_END = re.compile(r"(?<=[?!.])\s+|\n+")
# "... and how do I ...". Only with a clear question start: "pros and cons" and "is and was" stay whole.
_JOINED = re.compile(rf"(?:[,;]\s*|\s+)(?:and also|and then|and|also|plus)\s*,?\s+(?=(?:{_ASKS})\b)", re.I)
_OPENING = re.compile(r"^(?:(?:also|and|plus|then|second(?:ly)?)\b[,:]?\s*)+", re.I)
_LEANS = re.compile(r"\b(?:it|its|this|that|these|those|they|them|their|he|she|his|her|ones?|there|else|same|both)\b", re.I)


def split(message: str) -> list[str]:
    """The questions in a message that holds several. Empty for a single question."""
    pieces = [_OPENING.sub("", piece.strip(), count=1)
              for sentence in _SENTENCE_END.split(message) for piece in _JOINED.split(sentence)]
    questions = [p for p in pieces if _STARTS.match(p) and len(_words(p)) >= SHORTEST]
    if not 2 <= len(questions) <= MOST:
        return []
    if sum(len(_words(q)) for q in questions) < COVERED * len(_words(message)):
        return []
    if any(_LEANS.search(q) for q in questions[1:]) or _has_repeat(questions):
        return []
    return questions


def in_turn(results: list[list], k: int) -> list:
    """The first hit of every search, then the second of every search, and so on. Each chunk once."""
    picked = {}
    for rank in range(max(map(len, results), default=0)):
        for hits in results:
            if rank < len(hits):
                picked.setdefault(hits[rank].chunk_id, hits[rank])
    return list(picked.values())[:k]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _has_repeat(questions: list[str]) -> bool:
    words = [set(_words(q)) for q in questions]
    return any(len(a & b) >= SAME * min(len(a), len(b)) for i, a in enumerate(words) for b in words[:i])
