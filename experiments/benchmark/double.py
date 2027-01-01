"""Two questions in one message: how often is a right document found for both?

    python double.py --label double --sets emanual,wixqa,tatqa

Each question is joined with a related one of the same set, in one of four ways, and asked through the
service with and without `split_questions`.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import bench
import embedders  # noqa: F401  (registers the benchmark's embedders)
import public_data
import stack
from quarry.adapters.base import EMBEDDERS

PAIRS = 120             # per set
LONGEST = 30            # words
DEPTHS = (3, 5, 10)     # hits
ASKS = re.compile(r"(how|what|why|when|where|who|which|can|could|do|does|did|is|are|was|were|should)\b", re.I)
JOINED = ("{a}? {b}?", "{a}? Also, {b}?", "{a} and {b}?", "Hi, I have two questions. {a}? And {b}?")


def pairs(questions, embedder):
    """(first, second, message). The second is one of the five nearest questions with another answer."""
    single = [q for q in questions if ASKS.match(q["text"]) and len(q["text"].split()) <= LONGEST
              and len(re.findall(r"[?.!](?:\s|$)", q["text"])) <= 1]
    vectors = embedder.encode([q["text"] for q in single], is_query=True)
    made = []
    for i in range(0, len(single), max(1, len(single) // PAIRS)):
        near = [j for j in np.argsort(-vectors[i] @ vectors.T) if not set(single[i]["gold"]) & set(single[j]["gold"])]
        first, second = single[i], single[near[len(made) % 5]]
        a, b = (q["text"].rstrip(" ?.!") for q in (first, second))
        made.append((first, second, JOINED[len(made) % len(JOINED)].format(a=a, b=b[0].lower() + b[1:])))
    return made[:PAIRS]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--sets", default="emanual,wixqa,tatqa")
    args = parser.parse_args()
    embedder, results = EMBEDDERS.create("granite-small"), {}
    with stack.service({}) as client, ThreadPoolExecutor(bench.SCORING_CLIENTS) as pool:
        for name in public_data.names(args.sets):
            docs, questions = public_data.load(name)
            saved = bench.upload(client, name, docs)
            index_id = bench.build(client, saved["kb_id"], bench.INDEX)["id"]
            made, results[name] = pairs(questions, embedder), {}
            for how, split in (("whole", False), ("split", True)):
                def found(pair):
                    first, second, message = pair
                    answer = bench.ask(client, {"index_id": index_id, "query": message, "k": max(DEPTHS), "split_questions": split})
                    hits = [set(saved["documents"][h["document_id"]]) for h in answer["hits"]]
                    at = [next((n for n, h in enumerate(hits, 1) if h & set(q["gold"])), 999) for q in (first, second)]
                    return [at[0] <= 5, at[1] <= 5, *(max(at) <= k for k in DEPTHS), bool(answer["questions"])]
                share = np.mean(list(pool.map(found, made)), axis=0)
                names = ("first, top 5", "second, top 5", *(f"both, top {k}" for k in DEPTHS), "split")
                results[name][how] = {n: round(float(s), 3) for n, s in zip(names, share)}
                print(f"{name:16}{how:6}", results[name][how], flush=True)
    (bench.RESULTS / f"{args.label}.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
