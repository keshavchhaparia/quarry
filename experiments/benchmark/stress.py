"""Where the fast path bends: messy questions, and questions the documents do not answer.

    python stress.py found   [--sets tune]    is a right document in the first 1, 3, 5, 10 and 50?
    python stress.py messy   [--sets tune]    typos, speech-to-text style, filler, keywords only
    python stress.py spelling                 does correcting typos help, and does it hurt clean questions?
    python stress.py unanswered               can `similarity` tell that the answer is not there?

Offline, on lab.py's copy of the fast path. load.py measures many clients at once.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import unicodedata
from collections import Counter

import numpy as np

import public_data
from lab import Dataset, baseline, evaluate, fuse
from messy import MESSY

QUESTIONS = 200         # an even sample per set
RESULTS = public_data.CACHE.parent / "results" / "stress.json"


def sample(questions):
    return questions[:: max(1, len(questions) // QUESTIONS)][:QUESTIONS]


def one_slip_away(word):
    """What is left of a word with one letter taken out, and the word itself. Two words that share
    one of these differ by a single slip: a letter lost, added, changed or swapped with its neighbour."""
    return {word, *(word[:i] + word[i + 1:] for i in range(len(word)))}


class Speller:
    """Corrects a question's misspelt words to the closest word the documents use.

    Only a word that no document has, and only to a word they use `seen` times or more. Short words
    have too many neighbours. Capitals inside a word mean a name or a code. A different accent is
    how people type, not a different word, and is left alone."""

    def __init__(self, texts, shortest=5, seen=5):
        self.shortest, self.counts, by_key = shortest, Counter(), {}
        for t in texts:
            self.counts.update(re.findall(r"[^\W\d_]+", t.lower()))
        for word, count in self.counts.items():
            if count >= seen and len(word) >= shortest - 1:
                for key in one_slip_away(word):
                    by_key.setdefault(key, []).append(word)
        self.by_key = by_key

    def __call__(self, question):
        def fix(match):
            written = match.group()
            word = written.lower()
            if word in self.counts or len(word) < self.shortest or written[1:] != word[1:]:
                return written
            near = {w for key in one_slip_away(word) for w in self.by_key.get(key, ()) if plain(w) != plain(word)}
            return max(near, key=lambda w: (self.counts[w], w)) if near else written
        return re.sub(r"[^\W\d_]+", fix, question)


def plain(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def save(section, values):
    with RESULTS.with_suffix(".lock").open("w") as lock:        # sets may run side by side
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        results.setdefault(section, {}).update(values)
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")


def found(args):
    """The share of questions with at least one right document in the first n documents."""
    depths = (1, 3, 5, 10, 50)
    for name in args.sets:
        data = Dataset(name)
        ranks = []
        for q, dense, share in zip(data.questions, data.dense, data.shares):
            order = fuse(dense, share, candidates=100)[0]
            documents = [d for d in dict.fromkeys(data.sources[order]) if d not in (q.get("exclude") or ())]
            ranks.append(next((n for n, d in enumerate(documents, 1) if d in q["gold"]), 999))
        save("found", {name: {f"top {k}": round(float(np.mean(np.array(ranks) <= k)), 3) for k in depths}})


def messy(args):
    for name in args.sets:
        scores, clean = {}, Dataset(name)
        for how in MESSY:
            data = Dataset(name, questions_as=how)
            data.__dict__["matrix"] = clean.matrix                  # the documents do not change
            scores[how] = round(float(evaluate(data, baseline(data)).mean()), 4)
        save("messy", {name: scores})


def spelling(args):
    """Two answers to typos: correct the question first, or match pieces of words."""
    from ideas import share_of, word_pieces
    for name in args.sets:
        clean, scores = Dataset(name), {}
        speller = Speller(clean.texts)
        for how in ("as asked", "typos", "heavy typos"):
            data = Dataset(name, questions_as=how)
            data.__dict__["matrix"] = clean.matrix
            scores[how] = float(evaluate(data, baseline(data)).mean())
            pieces = [fuse(d, s)[0] for d, s in zip(data.dense, data.shares + 0.5 * share_of(data, word_pieces))]
            scores[f"{how}, word pieces"] = float(evaluate(data, pieces).mean())
            fixed = Dataset(name, questions_as=how, label="corrected3")
            fixed.__dict__["matrix"] = clean.matrix
            fixed.__dict__["raw"] = (*data.raw[:2], [{**q, "text": speller(q["text"])} for q in data.questions])
            scores[f"{how}, corrected"] = float(evaluate(fixed, baseline(fixed)).mean())
        save("spelling", {name: {k: round(v, 4) for k, v in scores.items()}})


def auc(right, wrong):
    """The chance that a random question with an answer scores above a random one without."""
    order = np.argsort(np.concatenate([wrong, right]), kind="stable")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[len(wrong):].sum() - len(right) * (len(right) + 1) / 2) / (len(right) * len(wrong)))


def unanswered(args):
    """`other topic`: questions of another set. `answer removed`: the same questions, with their right
    documents taken out, which is the hard case: the topic is there and the answer is not."""
    sets = [Dataset(n) for n in args.sets]
    for data, other in zip(sets, sets[1:] + sets[:1]):
        best = data.dense.max(1)
        away = (other.question_vectors @ data.matrix.T).max(1)
        removed = np.array([np.where(np.isin(data.sources, list(q["gold"])), -1, dense).max()
                            for q, dense in zip(data.questions, data.dense)])
        cut = float(np.percentile(best, 5))
        save("unanswered", {data.name: {
            "similarity, answerable (median)": round(float(np.median(best)), 3),
            "similarity, other topic (median)": round(float(np.median(away)), 3),
            "similarity, answer removed (median)": round(float(np.median(removed)), 3),
            "told apart, other topic": round(auc(best, away), 3),
            "told apart, answer removed": round(auc(best, removed), 3),
            "threshold that keeps 95%": round(cut, 3),
            "other topic stopped by it": round(float(np.mean(away < cut)), 3),
            "answer removed stopped by it": round(float(np.mean(removed < cut)), 3)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=("found", "messy", "spelling", "unanswered"))
    parser.add_argument("--sets", default="tune")
    args = parser.parse_args()
    args.sets = public_data.names(args.sets)
    {"found": found, "messy": messy, "spelling": spelling, "unanswered": unanswered}[args.test](args)
    for name, values in json.loads(RESULTS.read_text())[args.test].items():
        print(f"{name:10}", values)


if __name__ == "__main__":
    main()
