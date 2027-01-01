"""The same questions made harder, the way people type and speech-to-text writes."""
from __future__ import annotations

import random
import re
import zlib

FILLER = "hi yeah um so i was just wondering if you could help me with something basically {} yeah that's it thanks"
QUESTION_WORDS = set("a an the is are was were be do does did can could should would will what which who when where why how "
                     "i you he she it we they my your of to in on for with at by from as and or if that this there me "
                     "please have has".split())


def typos(text, every=4):
    """One slip in about every fourth word of four letters or more: two letters swapped, one lost or doubled."""
    rng = random.Random(zlib.crc32(text.encode()))

    def slip(match):
        w = match.group()
        if rng.random() > 1 / every:
            return w
        i = rng.randrange(1, len(w) - 1)
        return rng.choice((w[:i] + w[i + 1] + w[i] + w[i + 2:], w[:i] + w[i + 1:], w[:i] + w[i] + w[i:]))
    return re.sub(r"[^\W\d_]{4,}", slip, text)


def spoken(text):
    """As speech-to-text without formatting: lower case, no punctuation, codes and numbers spelled apart."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    text = re.sub(r"(?<=\d)(?=[^\W\d])|(?<=[^\W\d])(?=\d)", " ", text)
    return " ".join(text.split())


def keywords_only(text):
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in QUESTION_WORDS]
    return " ".join(sorted(words, key=len, reverse=True)[:3]) or text


MESSY = {"as asked": lambda t: t, "typos": typos, "heavy typos": lambda t: typos(t, every=1.5), "spoken": spoken,
         "filler": lambda t: FILLER.format(t), "3 keywords": keywords_only}
