"""Which embedder? Dense retrieval alone, scored in memory from cached vectors (an offline number).

    python embed.py <name> --sets tune --device mps     embeds the documents first
    python embedders.py score <name> [--sets tune]      quality
    python embedders.py time <name>                     one query at a time on this machine's CPU
    python embedders.py table

An exact scan in memory gives the same ranking as the service with keywords off. A winner is then
run through the service like any other change. Importing this file registers the candidates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import public_data
from scoring import mean_interval, percentiles, score
from stack import REPO
from vector_cache import VectorCache

sys.path.insert(0, str(REPO))
from quarry.adapters import embedders as _shipped  # noqa: F401  (registers the shipped ones)
from quarry.adapters.base import EMBEDDERS
from quarry.adapters.embedders.sentence_transformer import _STBase

BASELINE = "gte-base"
DEPTH = 100
CANDIDATES = {      # name: (model, dimensions, query prefix, passage prefix), prefixes from each model card
    "modernbert-embed": ("nomic-ai/modernbert-embed-base", 768, "search_query: ", "search_document: "),
    "gte-modernbert": ("Alibaba-NLP/gte-modernbert-base", 768, "", ""),
    "arctic-m": ("Snowflake/snowflake-arctic-embed-m", 768,
                 "Represent this sentence for searching relevant passages: ", ""),
    "granite-small": ("ibm-granite/granite-embedding-small-english-r2", 384, "", ""),
    "granite-multilingual": ("ibm-granite/granite-embedding-97m-multilingual-r2", 384, "", ""),
}
for _name, (_model, _dim, _query, _passage) in CANDIDATES.items():
    if _name not in EMBEDDERS:
        EMBEDDERS.register(_name)(type(_name, (_STBase,), {
            "model_id": _model, "dim": _dim, "query_prefix": _query, "passage_prefix": _passage}))


def queries(name, questions):
    """Question vectors, cached: this script measures quality; `time` measures speed."""
    cache = VectorCache(public_data.CACHE / "query_vectors", name)
    texts = [q["text"] for q in questions]
    found = cache.get(texts)
    if any(v is None for v in found):
        cache.put(texts, EMBEDDERS.create(name).encode(texts, is_query=True))
        found = cache.get(texts)
    return np.stack(found)


def dense_scores(name, dataset):
    """nDCG@10 per question, over the same chunks the service makes."""
    from embed import chunks_of
    docs, questions = public_data.load(dataset)
    texts, sources = zip(*chunks_of(docs))
    vectors = VectorCache(public_data.CACHE / "vectors", name).get(list(texts))
    if any(v is None for v in vectors):
        raise SystemExit(f"{name} {dataset}: run embed.py first")
    matrix = np.stack(vectors)
    out = []
    for vector, q in zip(queries(name, questions), questions):
        similarity = matrix @ vector
        top = np.argpartition(-similarity, min(DEPTH, len(similarity) - 1))[:DEPTH]
        ranked = [sources[i] for i in top[np.argsort(-similarity[top])]]
        out.append(score(ranked, q["gold"], q.get("exclude") or ())["ndcg@10"])
    return out


def save(name, values):
    path = public_data.CACHE.parent / "results" / "embedders.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results.setdefault(name, {}).update(values)
    path.write_text(json.dumps(results, indent=1) + "\n")


def scores_file(name):
    return public_data.CACHE / "scores" / f"dense-{name}.json"


def score_embedder(args):
    path = scores_file(args.name)
    done = json.loads(path.read_text()) if path.exists() else {}
    for dataset in public_data.names(args.sets):
        if dataset not in done:
            done[dataset] = dense_scores(args.name, dataset)
            path.write_text(json.dumps(done))
        print(args.name, dataset, round(float(np.mean(done[dataset])), 4), flush=True)
    save(args.name, {"ndcg@10": {d: round(float(np.mean(v)), 4) for d, v in done.items()}})
    if args.name != BASELINE and scores_file(BASELINE).exists():
        base = json.loads(scores_file(BASELINE).read_text())
        shared = [d for d in done if d in base]
        gain = mean_interval([np.array(done[d]) - np.array(base[d]) for d in shared])
        save(args.name, {f"gain_over_{BASELINE}": [round(x, 4) for x in gain], "gain_sets": shared})
        print("average gain", [round(x, 4) for x in gain], "over", shared)


def time_embedder(args):
    texts = [q["text"] for q in public_data.load("wixqa")[1][:120]]
    embedder = EMBEDDERS.create(args.name)
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        embedder.encode([t], is_query=True)
        ms.append((time.perf_counter() - t0) * 1000)
    result = {**percentiles(ms[20:]), "threads": int(os.environ.get("QUARRY_TORCH_THREADS", 0)),
              "load_average": round(os.getloadavg()[0], 1)}
    save(args.name, {"cpu_ms": result})
    print(args.name, result)


def table(_):
    results = json.loads((public_data.CACHE.parent / "results" / "embedders.json").read_text())
    sets = list(results[BASELINE]["ndcg@10"])
    print("| embedder | " + " | ".join(sets) + " | average | gain (95% interval) | ms per query, p50 / p95 |")
    print("|---" * (len(sets) + 4) + "|")
    for name, r in results.items():
        values = [r["ndcg@10"].get(s) for s in sets]
        mean = f"{np.mean(values):.3f}" if None not in values else ""
        gain = r.get(f"gain_over_{BASELINE}")
        ms = r.get("cpu_ms")
        print(f"| {name} | " + " | ".join("" if v is None else f"{v:.3f}" for v in values) + f" | {mean} | "
              + (f"{gain[0]:+.3f} ({gain[1]:+.3f} to {gain[2]:+.3f})" if gain else "") + " | "
              + (f"{ms['p50']:.0f} / {ms['p95']:.0f}" if ms else "") + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for command, do in (("score", score_embedder), ("time", time_embedder)):
        p = commands.add_parser(command)
        p.add_argument("name")
        p.add_argument("--sets", default="tune")
        p.set_defaults(do=do)
    commands.add_parser("table").set_defaults(do=table)
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
