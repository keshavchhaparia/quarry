"""Ranking ideas for lab.py. Each takes a Dataset and returns, per question, chunk positions best first.

An idea that needs nothing new at question time (a different index, a different sum) costs no
latency. The ones that do say so. Nothing here knows which dataset it runs on.
"""
from __future__ import annotations

import json
import re
from array import array

import numpy as np
import psycopg
from scipy import sparse

import lab
import stack
from embedders import queries
from lab import Dataset, bm25, fuse, top


def ranked(data, dense=None, shares=None, **settings):
    dense = data.dense if dense is None else dense
    shares = data.shares if shares is None else shares
    return [fuse(d, s, **settings)[0] for d, s in zip(dense, shares)]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


# ------------------------------------------------------------------------------ keywords
def keyword_settings(k1, b):
    return lambda data: ranked(data, shares=data.keyword(bm25(data.chunk_words, k1, b, length=data.chunk_lengths)))


def tokens(text):
    return re.findall(r"\w+", text.lower())


def stems(words):
    """{word: stem, or "" for a stop word}, from Postgres."""
    with psycopg.connect(stack.DATABASE_URL) as c:
        rows = c.execute("SELECT w, (ts_lexize('english_stem', w))[1] FROM unnest(%s::text[]) w", (words,)).fetchall()
    return {w: s or "" for w, s in rows}


def grams(texts, make, vocabulary, grow):
    rows, columns = array("i"), array("i")
    for n, text in enumerate(texts):
        for g in make(text):
            column = vocabulary.setdefault(g, len(vocabulary)) if grow else vocabulary.get(g)
            if column is not None:
                rows.append(n)
                columns.append(column)
    m = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, columns)), shape=(len(texts), len(vocabulary)))
    m.sum_duplicates()
    return m


def share_of(data, make):
    vocabulary = {}
    asked = grams([q["text"] for q in data.questions], make, vocabulary, True)       # only words that get asked
    counts = grams(data.texts, make, vocabulary, False)
    scores = bm25(counts)
    asked = (asked > 0).astype(np.float32)
    best = np.asarray(scores.max(0).todense()).ravel()
    return np.asarray((asked @ scores.T).todense(), dtype=np.float32) / np.maximum(asked @ best, 1e-9)[:, None]


def pairs(text):
    words = tokens(text)
    return [f"{a} {b}" for a, b in zip(words, words[1:])]


def word_pieces(text):
    """Three-letter pieces of every word: matches a misspelt word in part."""
    return [w[i:i + 3] for word in tokens(text) if len(word) > 2 for w in [f"_{word}_"] for i in range(len(w) - 2)]


def with_extra_keywords(make, amount):
    return lambda data: ranked(data, shares=data.shares + amount * share_of(data, make))


# ------------------------------------------------------------------------------- meaning
def centred(amount):
    """Take away what all chunks have in common, so what is left tells them apart."""
    def idea(data):
        mean = data.matrix.mean(0) * amount
        return ranked(data, dense=unit(data.question_vectors - mean) @ unit(data.matrix - mean).T)
    return idea


def expanded(chunks, amount):
    """Move the question towards its own best results and search again (a second database query)."""
    def idea(data):
        out = []
        for question, dense, share in zip(data.question_vectors, data.dense, data.shares):
            best = fuse(dense, share)[0][:chunks]
            moved = unit(question + amount * data.matrix[best].mean(0))
            out.append(fuse(data.matrix @ moved, share)[0])
        return out
    return idea


def two_models(other, amount=0.5):
    """Average the cosines of two embedders (both read the question, both are stored)."""
    def scaled(x):
        return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)

    def idea(data):
        second = queries(other, data.questions) @ data.vectors(other).T
        return ranked(data, dense=(1 - amount) * scaled(data.dense) + amount * scaled(second))
    return idea


# ----------------------------------------------------------------------------- documents
def document_groups(data):
    _, group = np.unique(data.sources, return_inverse=True)
    return group


def document_context(amount):
    """Each chunk's vector gets some of its whole document's average, when the index is built."""
    def idea(data):
        group = document_groups(data)
        total = np.zeros((group.max() + 1, data.matrix.shape[1]), np.float32)
        np.add.at(total, group, data.matrix)
        return ranked(data, dense=data.question_vectors @ unit((1 - amount) * data.matrix + amount * unit(total)[group]).T)
    return idea


def neighbours(amount):
    """Each chunk's vector gets some of the chunks just before and after it in its document."""
    def idea(data):
        m, same = data.matrix, data.sources[1:] == data.sources[:-1]
        near = np.zeros_like(m)
        near[1:][same] += m[:-1][same]
        near[:-1][same] += m[1:][same]
        return ranked(data, dense=data.question_vectors @ unit(m + amount * near).T)
    return idea


def document_keywords(amount):
    """Keywords may match anywhere in the document, not only in this chunk."""
    def idea(data):
        group = document_groups(data)
        gather = sparse.csr_matrix((np.ones(len(group), np.float32), (group, np.arange(len(group)))))
        whole = data.keyword(bm25(sparse.csr_matrix(gather @ data.chunk_words)))[:, group]
        return ranked(data, shares=(1 - amount) * data.shares + amount * whole)
    return idea


def several_matches(amount):
    """A document's other candidates add a little to its best one."""
    def idea(data):
        out = []
        for dense, share in zip(data.dense, data.shares):
            order, scores = fuse(dense, share)
            by_document = {}
            for i, s in zip(order, scores):
                by_document.setdefault(data.sources[i], []).append(s)
            total = {d: s[0] + amount * sum(x * 0.5 ** n for n, x in enumerate(s[1:])) for d, s in by_document.items()}
            out.append(sorted(total, key=lambda d: -total[d]))
        return out
    return idea


# ----------------------------------------------------------------------------- combining
def fixed_scale(low_rank):
    """Scale the cosine down to its value at a deeper rank, instead of the last candidate's."""
    def idea(data):
        out = []
        for dense, share in zip(data.dense, data.shares):
            near = top(dense, low_rank)
            low, high = dense[near[-1]], dense[near[0]]
            pool = np.unique(np.concatenate([near[:30], top(share, 30)]))
            score = np.clip((dense[pool] - low) / max(high - low, 1e-9), 0, None) + share[pool]
            out.append(pool[np.argsort(-score, kind="stable")].tolist())
        return out
    return idea


def rescored(low_rank=30):
    """Every candidate gets both scores, also the ones only one search found."""
    def idea(data):
        out = []
        for dense, share in zip(data.dense, data.shares):
            near = top(dense, low_rank)
            low, high = dense[near[-1]], dense[near[0]]
            pool = np.union1d(near[:30], top(share, 30))
            score = (dense[pool] - low) / max(high - low, 1e-9) + share[pool]
            out.append(pool[np.argsort(-score, kind="stable")].tolist())
        return out
    return idea


# ------------------------------------------------------------- word pairs, done properly
def content_pairs(data):
    """Pairs of neighbouring words after stemming and dropping stop words: "resetting the terminal"
    and "terminal resets" differ, "reset terminal" and "resetting the terminals" match."""
    asked = [tokens(q["text"]) for q in data.questions]
    texts = [tokens(t) for t in data.texts]
    stem = stems(sorted({w for words in (*asked, *texts) for w in words}))

    def make(words):
        kept = [s for s in (stem[w] for w in words) if s]
        return [f"{a} {b}" for a, b in zip(kept, kept[1:])]
    return asked, texts, make


def joint(amount, k1=1.5, b=0.75):
    """Words and pairs in one BM25 sum. A question is scored against the best that its words and
    pairs together could reach, so the weight of keywords as a whole does not grow."""
    def shares(data):
        asked, texts, make = content_pairs(data)
        vocabulary = {}
        wanted = (grams(asked, make, vocabulary, True) > 0).astype(np.float32)
        pair_scores = bm25(grams(texts, make, vocabulary, False), k1, b)
        word_scores = bm25(data.chunk_words, k1, b, length=data.chunk_lengths)

        def total(q, s):
            return np.asarray((q @ s.T).todense(), dtype=np.float32), q @ np.asarray(s.max(0).todense()).ravel()
        words, most_words = total(data.question_words, word_scores)
        pairs_, most_pairs = total(wanted, pair_scores)
        return (words + amount * pairs_) / np.maximum(most_words + amount * most_pairs, 1e-9)[:, None]
    return shares


def joint_pairs(amount, weight=1.0, **settings):
    return lambda data: ranked(data, shares=joint(amount, **settings)(data), weight=weight)


def both(other, pairs_amount, **settings):
    """A second embedder and word pairs."""
    def idea(data):
        def scaled(x):
            return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        second = queries(other, data.questions) @ data.vectors(other).T
        return ranked(data, dense=scaled(data.dense) + scaled(second), shares=joint(pairs_amount, **settings)(data))
    return idea


def chunk_size(*sizes):
    """Other chunk sizes. With several, a document's rank is its best over all of them."""
    def idea(data):
        lists = []
        for size in sizes:
            other = data if size is None else Dataset(data.name, max_tokens=size)
            lists.append([[(s, str(other.sources[i])) for i, s in zip(*fuse(d, k))]
                          for d, k in zip(other.dense, other.shares)])
        out = []
        for found in zip(*lists):
            best = {}
            for s, document in (hit for hits in found for hit in hits):
                best[document] = max(s, best.get(document, 0))
            out.append(sorted(best, key=lambda d: -best[d]))
        return out
    return idea


def pairs_added(amount, k1, b, weight=1.0):
    """Word pairs on top of the words' own share, with stemmed pairs and one BM25 setting."""
    def idea(data):
        asked, texts, make = content_pairs(data)
        vocabulary = {}
        wanted = (grams(asked, make, vocabulary, True) > 0).astype(np.float32)
        scores = bm25(grams(texts, make, vocabulary, False), k1, b)
        reach = wanted @ np.asarray(scores.max(0).todense()).ravel()
        extra = np.asarray((wanted @ scores.T).todense(), dtype=np.float32) / np.maximum(reach, 1e-9)[:, None]
        return ranked(data, shares=data.keyword(bm25(data.chunk_words, k1, b, length=data.chunk_lengths)) + amount * extra, weight=weight)
    return idea


def pairs_among_candidates(amount, k1=1.5, b=0.75, divide_by="all", rarity=sum, table_boost=0, table_from=0.15):
    """Word pairs looked for only in the chunks both searches already found: nothing more is stored.
    A pair counts by how rare its words are, and only by being there or not. With table_boost, it
    counts for more in chunks where numbers are over table_from of the words."""
    def idea(data):
        words = bm25(data.chunk_words, k1, b, length=data.chunk_lengths)
        shares = data.keyword(words)
        numbers = 1 - data.chunk_lengths / np.maximum(np.asarray(data.chunk_words.sum(1)).ravel(), 1)
        weight = amount * (1 + table_boost * np.maximum(numbers - table_from, 0))
        stem = stems(sorted({w for q in data.questions for w in tokens(q["text"])}))
        has_pair = {}

        def pairs_of(i):
            if i not in has_pair:
                kept = [s for s in (all_stems(w) for w in tokens(data.texts[i])) if s]
                has_pair[i] = set(zip(kept, kept[1:]))
            return has_pair[i]
        cache = {}

        def all_stems(word):
            return cache.get(word, word)
        needed = {i for d, s in zip(data.dense, shares) for i in fuse(d, s, candidates=30)[0]}
        needed |= {int(i) for d, s in zip(data.dense, shares) for i in np.concatenate([top(d, 30), top(s, 30)])}
        cache.update(stems(sorted({w for i in needed for w in tokens(data.texts[i])})))
        n = len(data.texts)
        frequency = word_frequency(data)
        out = []
        for q, dense, share in zip(data.questions, data.dense, shares):
            kept = [s for s in (stem[w] for w in tokens(q["text"])) if s]
            asked = {p: rarity(np.log(1 + (n + 0.5) / (frequency.get(w, 0) + 0.5)) for w in p) for p in zip(kept, kept[1:])}
            near, matched = top(dense, 30), top(share, 30)
            low, high = dense[near[-1]], dense[near[0]]
            score = dict(zip(near.tolist(), ((dense[near] - low) / max(high - low, 1e-9)).tolist()))
            for i in matched.tolist():
                if share[i] > 0:
                    score[i] = score.get(i, 0) + float(share[i])
            if asked:
                got = {i: sum(asked[p] for p in asked.keys() & pairs_of(i)) for i in score}
                whole = sum(asked.values()) if divide_by == "all" else \
                    sum(asked[p] for p in asked if any(p in pairs_of(i) for i in score))
                if whole:
                    score = {i: s + weight[i] * got[i] / whole for i, s in score.items()}
            out.append(sorted(score, key=lambda i: (-score[i], i))[:50])
        return out
    return idea


def word_frequency(data):
    """{stem: number of chunks with it}, from the cached Postgres words."""
    seen = {}
    for words in json.loads((lab.FOLDER / f"words-{data.name}-chunks.json").read_text()):
        for word, _ in words:
            seen[word] = seen.get(word, 0) + 1
    return seen


def replaced_by(other):
    return lambda data: ranked(data, dense=queries(other, data.questions) @ data.vectors(other).T)


IDEAS = {
    "semantic only": lambda d: ranked(d, weight=0),
    "keywords only": lambda d: [top(s, 50).tolist() for s in d.shares],
    "keywords x0.5": lambda d: ranked(d, weight=0.5),
    "keywords x1.5": lambda d: ranked(d, weight=1.5),
    "bm25 k1=0.9 b=0.4": keyword_settings(0.9, 0.4),
    "bm25 k1=1.2 b=0.5": keyword_settings(1.2, 0.5),
    "bm25 k1=2 b=0.9": keyword_settings(2.0, 0.9),
    "word pairs +0.25": with_extra_keywords(pairs, 0.25),
    "word pairs +0.5": with_extra_keywords(pairs, 0.5),
    "word pieces +0.25": with_extra_keywords(word_pieces, 0.25),
    "word pieces +0.5": with_extra_keywords(word_pieces, 0.5),
    "centred 0.5": centred(0.5),
    "centred 1": centred(1.0),
    "expanded 3 chunks 0.3": expanded(3, 0.3),
    "expanded 5 chunks 0.5": expanded(5, 0.5),
    "two models: gte-base": two_models("gte-base"),
    "two models: multilingual": two_models("granite-multilingual"),
    "two models: modernbert": two_models("modernbert-embed"),
    "document context 0.1": document_context(0.1),
    "document context 0.2": document_context(0.2),
    "document context 0.4": document_context(0.4),
    "neighbours 0.1": neighbours(0.1),
    "neighbours 0.25": neighbours(0.25),
    "document keywords 0.3": document_keywords(0.3),
    "document keywords 0.6": document_keywords(0.6),
    "several matches 0.1": several_matches(0.1),
    "several matches 0.3": several_matches(0.3),
    "deeper scale 100": fixed_scale(100),
    "both scores for all": rescored(30),
    "both scores, scale 100": rescored(100),
    "joint pairs 0.25": joint_pairs(0.25),
    "joint pairs 0.5": joint_pairs(0.5),
    "joint pairs 1": joint_pairs(1.0),
    "joint pairs 0.5, keywords x1.25": joint_pairs(0.5, weight=1.25),
    "joint pairs 0.5, k1=1.2 b=0.5": joint_pairs(0.5, k1=1.2, b=0.5),
    "joint pairs 0.5, k1=0.9 b=0.4": joint_pairs(0.5, k1=0.9, b=0.4),
    "modernbert + joint pairs 0.5": both("modernbert-embed", 0.5),
    "gte-base + joint pairs 0.5": both("gte-base", 0.5),
    "gte-base instead": replaced_by("gte-base"),
    "modernbert instead": replaced_by("modernbert-embed"),
    "multilingual instead": replaced_by("granite-multilingual"),
    "pairs added 0.25, k1=1.2 b=0.5": pairs_added(0.25, 1.2, 0.5),
    "pairs added 0.5, k1=1.2 b=0.5": pairs_added(0.5, 1.2, 0.5),
    "pairs added 0.5, k1=0.9 b=0.4": pairs_added(0.5, 0.9, 0.4),
    "pairs added 0.5, k1=1.5 b=0.75": pairs_added(0.5, 1.5, 0.75),
    "two models: bge-small": two_models("bge-small"),
    "chunks of 100": chunk_size(100),
    "chunks of 400": chunk_size(400),
    "chunks of 200 and 100": chunk_size(None, 100),
    "chunks of 200 and 400": chunk_size(None, 400),
    "pairs in candidates 0.25": pairs_among_candidates(0.25),
    "pairs in candidates 0.5": pairs_among_candidates(0.5),
    "pairs in candidates 0.25, of found": pairs_among_candidates(0.25, divide_by="found"),
    "pairs in candidates 0.25, of found, k1=1.2 b=0.5": pairs_among_candidates(0.25, 1.2, 0.5, "found"),
    "pairs in candidates 0.5, k1=1.2 b=0.5": pairs_among_candidates(0.5, 1.2, 0.5),
}
