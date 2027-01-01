"""An offline copy of the fast path, for trying ranking ideas in seconds.

    python lab.py check                 does it match the service's scores?
    python lab.py run [--sets tune]     every idea in ideas.py; finished ones are skipped
    python lab.py table                 each idea against the baseline

Vectors come from the cache that embed.py fills. Words come from Postgres's own English parser, so
keyword scores are the service's. No model is loaded unless an idea needs question vectors that are
not cached yet. A winner still has to be confirmed through the service.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

import public_data
from embed import chunks_of
from embedders import queries
from scoring import mean_interval, score
from vector_cache import VectorCache

from quarry.ingest.table_rows import row_texts
from quarry.retrieval.query import ROW_HANDICAP

FOLDER = public_data.CACHE / "lab"
CANDIDATES, KEYWORD_WEIGHT = 30, 1.0      # per arm; 1.0 is what hybrid_weight 0.25 means
K1, B, MAX_POSTINGS = 1.5, 0.75, 2000     # quarry/config.py
NUMBER = re.compile(r"^[-+]?[0-9.,/%]+$")


def postgres_words(texts):
    """[(word, count), ...] for each text, from to_tsvector('english')."""
    import psycopg
    import stack
    out = []
    with psycopg.connect(stack.DATABASE_URL) as c, c.cursor() as cur:
        for i in range(0, len(texts), 1000):
            cur.execute("SELECT (SELECT json_agg(json_build_array(t.lexeme, cardinality(t.positions))) "
                        "FROM unnest(to_tsvector('english', x)) t) FROM unnest(%s::text[]) WITH ORDINALITY u(x, n) "
                        "ORDER BY n", (texts[i:i + 1000],))
            out += [row[0] or [] for row in cur.fetchall()]
    return out


def word_matrix(name, part, texts, vocabulary):
    """Counts, one row per text and one column per word. `vocabulary` grows."""
    path = FOLDER / f"words-{name}-{part}.json"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(postgres_words([t.replace("\x00", "") for t in texts])))
    rows, columns, counts = [], [], []
    for n, words in enumerate(json.loads(path.read_text())):
        for word, count in words:
            rows.append(n)
            columns.append(vocabulary.setdefault(word, len(vocabulary)))
            counts.append(count)
    return sparse.csr_matrix((counts, (rows, columns)), shape=(len(texts), len(vocabulary)), dtype=np.float32)


def bm25(counts, k1=K1, b=B, max_postings=MAX_POSTINGS, length=None):
    """BM25 score of every word in every chunk, as migrations/007 computes it (chunks x words).
    `length` is each chunk's; by default every word counts."""
    n = counts.shape[0]
    length = np.asarray(counts.sum(1)).ravel() if length is None else length
    df = np.asarray((counts > 0).sum(0)).ravel()
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    m = counts.tocoo()
    norm = k1 * (1 - b + b * length[m.row] / length[length > 0].mean())
    scores = sparse.csc_matrix((idf[m.col] * m.data * (k1 + 1) / (m.data + norm), (m.row, m.col)), shape=m.shape)
    for column in np.flatnonzero(np.diff(scores.indptr) > max_postings):
        values = scores.data[scores.indptr[column]:scores.indptr[column + 1]]
        values[np.argsort(-values, kind="stable")[max_postings:]] = 0
    scores.eliminate_zeros()
    return scores


@dataclass
class Dataset:
    name: str
    embedder: str = "granite-small"
    max_tokens: int | None = None       # None is the benchmark's own chunk size
    questions_as: str = ""              # a name in messy.MESSY: the same questions, made harder
    label: str = ""                     # keeps the cached words of changed questions apart

    @cached_property
    def raw(self):
        docs, questions = public_data.load(self.name)
        texts, sources = zip(*chunks_of([d for d in docs if d["text"].strip() or d["title"].strip()],
                                        self.max_tokens))
        if self.questions_as:
            from messy import MESSY
            from stress import sample
            questions = [{**q, "text": MESSY[self.questions_as](q["text"])} for q in sample(questions)]
        return list(texts), np.array(sources), questions

    texts = property(lambda self: self.raw[0])
    sources = property(lambda self: self.raw[1])
    questions = property(lambda self: self.raw[2])

    def vectors(self, embedder, texts=None):
        found = VectorCache(public_data.CACHE / "vectors", embedder).get(self.texts if texts is None else texts)
        if any(v is None for v in found):
            raise LookupError(f"{embedder} has no vectors for {self.name}")
        return np.stack(found)

    @cached_property
    def matrix(self):
        return self.vectors(self.embedder)

    @cached_property
    def question_vectors(self):
        return queries(self.embedder, self.questions)

    @cached_property
    def dense(self):
        """Cosine of every question with every chunk, or with a row of its table if that is nearer."""
        cosines = self.question_vectors @ self.matrix.T
        owners, rows = zip(*[(n, row) for n, text in enumerate(self.texts) for row in row_texts(text)] or [((), ())])
        if rows:
            owners = np.array(owners)
            first = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
            nearest = np.maximum.reduceat(self.question_vectors @ self.vectors(self.embedder, rows).T, first, axis=1) - ROW_HANDICAP
            cosines[:, owners[first]] = np.maximum(cosines[:, owners[first]], nearest)
        return cosines

    @cached_property
    def _words(self):
        vocabulary = {}
        part = f"chunks-{self.max_tokens}" if self.max_tokens else "chunks"
        chunks = word_matrix(self.name, part, self.texts, vocabulary)
        size = len(vocabulary)
        asked = word_matrix(self.name, "-".join(filter(None, ("questions", self.questions_as, self.label))), [q["text"] for q in self.questions], vocabulary)
        is_word = np.array([not NUMBER.match(w) for w in list(vocabulary)[:size]])
        return chunks, asked[:, :size].astype(bool).astype(np.float32), np.asarray(chunks[:, is_word].sum(1)).ravel()

    chunk_words = property(lambda self: self._words[0])
    question_words = property(lambda self: self._words[1])
    chunk_lengths = property(lambda self: self._words[2])      # without numbers

    def keyword(self, scores=None):
        """Each question's share of the best score its words could reach (questions x chunks, dense)."""
        scores = self.bm25 if scores is None else scores
        best = np.asarray(scores.max(0).todense()).ravel()
        reachable = np.maximum(self.question_words @ best, 1e-9)
        return np.asarray((self.question_words @ scores.T).todense(), dtype=np.float32) / reachable[:, None]

    @cached_property
    def bm25(self):
        return bm25(self.chunk_words, length=self.chunk_lengths)

    @cached_property
    def shares(self):
        return self.keyword()


def top(values, k):
    k = min(k, len(values))
    best = np.argpartition(-values, k - 1)[:k]
    return best[np.lexsort((best, -values[best]))]


def fuse(dense, share, weight=KEYWORD_WEIGHT, candidates=CANDIDATES):
    """One question: (chunk positions best first, their scores), as retrieval/query.py fuses."""
    near = top(dense, candidates)
    low, high = dense[near[-1]], dense[near[0]]
    scores = dict(zip(near.tolist(), ((dense[near] - low) / (high - low) if high > low else np.ones(len(near))).tolist()))
    if weight:
        for i in top(share, candidates).tolist():
            if share[i] > 0:
                scores[i] = scores.get(i, 0) + weight * float(share[i])
    order = sorted(scores, key=lambda i: (-scores[i], i))[:candidates]
    return order, [scores[i] for i in order]


def evaluate(data, rankings):
    """nDCG@10 per question, given each question's chunk positions or document names."""
    out = []
    for q, ranked in zip(data.questions, rankings):
        docs = [r if isinstance(r, str) else data.sources[r] for r in ranked]
        out.append(score(docs, q["gold"], q.get("exclude") or ())["ndcg@10"])
    return np.array(out)


def baseline(data):
    return [fuse(d, s)[0] for d, s in zip(data.dense, data.shares)]


def check(args):
    service = json.loads((public_data.CACHE / "scores" / f"{args.against}.json").read_text())
    for name in public_data.names(args.sets):
        mine = evaluate(data := Dataset(name), baseline(data))
        theirs = np.array(service[name]["ndcg@10"])
        print(f"{name:10} lab {mine.mean():.4f}  service {theirs.mean():.4f}  "
              f"same question score: {np.mean(np.abs(mine - theirs) < 1e-6):.1%}", flush=True)


def saved_scores(name):
    path = FOLDER / f"scores-{name}.json"
    return path, json.loads(path.read_text()) if path.exists() else {}


def run(args):
    """Score ideas not scored yet. Sets are independent, so they can run side by side."""
    from ideas import IDEAS
    for name in public_data.names(args.sets):
        path, saved = saved_scores(name)
        data = Dataset(name)
        ideas = {"baseline": baseline, **IDEAS}
        for idea in args.only.split(",") if args.only else ideas:
            if idea in saved:
                continue
            try:
                saved[idea] = evaluate(data, ideas[idea](data)).round(5).tolist()
            except LookupError as missing:
                print(missing)
                continue
            path.write_text(json.dumps(saved))
        print(name, "done", flush=True)


def table(args):
    names = public_data.names(args.sets)
    scores = {n: saved_scores(n)[1] for n in names}
    results = {}
    for idea in dict.fromkeys(i for s in scores.values() for i in s if i != "baseline"):
        change = {n: np.subtract(s[idea], s["baseline"]) for n, s in scores.items() if idea in s}
        results[idea] = {"gain": [round(x, 4) for x in mean_interval(list(change.values()))],
                         "sets": {n: round(float(c.mean()), 4) for n, c in change.items()}}
    results = dict(sorted(results.items(), key=lambda r: -r[1]["gain"][0]))
    (public_data.CACHE.parent / "results" / f"ideas-{args.sets}.json").write_text(json.dumps(
        {"baseline": {n: round(float(np.mean(s["baseline"])), 4) for n, s in scores.items()}, **results}, indent=1) + "\n")
    print("| idea | average change (95% interval) | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 2) + "|")
    for idea, r in results.items():
        print(f"| {idea} | {r['gain'][0]:+.4f} ({r['gain'][1]:+.4f} to {r['gain'][2]:+.4f}) | "
              + " | ".join(f"{r['sets'][n]:+.3f}" if n in r["sets"] else "" for n in names) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "run", "table"))
    parser.add_argument("--sets", default="tune")
    parser.add_argument("--only")
    parser.add_argument("--against", default="5-granite-small")
    args = parser.parse_args()
    {"check": check, "run": run, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
