"""One large index: every benchmark set copied into a single knowledge base of about 285,000 chunks.

    python scale.py build      copy the chunks and vectors, then time Quarry's own index steps
    python scale.py ask        quality and speed, next to the same questions asked of each set's own index
    python scale.py delete

Needs the sets to be indexed already (bench.py run --sets all). The documents are real and of every
kind at once, which is harder than one large set of one kind.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import psycopg

import public_data
import stack
from bench import INDEX, RESULTS, ask, build
from scoring import mean_interval, percentiles, score

INDEX_ID = "00000000-0000-4000-8000-000000000001"
OFFSET = 10 ** 9            # a copied chunk's id is its old id plus this
QUESTIONS = 50              # per set
OUTPUT = RESULTS / "scale.json"


def database():
    return psycopg.connect(stack.DATABASE_URL, autocommit=True, options="-c search_path=quarry,public")


def save(values):
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    OUTPUT.write_text(json.dumps({**results, **values}, indent=1) + "\n")
    print(json.dumps(values, indent=1), flush=True)


def build_combined(_):
    import os
    os.environ.update(QUARRY_DATABASE_URL=stack.DATABASE_URL, QUARRY_ENV="local")
    from quarry.db import conn
    from quarry.ingest import ann, pipeline
    with stack.service() as client:
        sources = [build(client, json.loads((public_data.CACHE / "run" / f"{n}.json").read_text())["kb_id"], INDEX)["id"]
                   for n in public_data.names("all")]
    delete(_)
    seconds = {}
    with database() as c:
        c.execute("INSERT INTO indexes (id, collection_id, config, config_hash, embedder_name, embedding_dim, status) "
                  "SELECT %s, collection_id, config, 'combined', embedder_name, embedding_dim, 'building' "
                  "FROM indexes WHERE id = %s", (INDEX_ID, sources[0]))
        c.execute("INSERT INTO chunks (id, index_id, document_id, ordinal, heading, content, token_count, meta) "
                  "SELECT id + %s, %s, document_id, ordinal, heading, content, token_count, meta FROM chunks "
                  "WHERE index_id = ANY(%s::uuid[])", (OFFSET, INDEX_ID, sources))
        c.execute("INSERT INTO chunk_vectors_384 (chunk_id, index_id, embedding) SELECT chunk_id + %s, %s, embedding "
                  "FROM chunk_vectors_384 WHERE index_id = ANY(%s::uuid[])", (OFFSET, INDEX_ID, sources))
        chunks = c.execute("SELECT count(*) FROM chunks WHERE index_id = %s", (INDEX_ID,)).fetchone()[0]
    for step in ("build_keyword_postings", "build_index_words"):
        t0 = time.time()
        with conn() as c, c.cursor() as cur:
            getattr(pipeline, step)(cur, INDEX_ID)
            c.commit()
        seconds[step] = round(time.time() - t0)
    t0 = time.time()
    built = ann.build_ann_index(INDEX_ID, 384, chunks)
    seconds["build_ann_index"] = round(time.time() - t0)
    with database() as c:
        c.execute("UPDATE indexes SET status = 'ready', chunk_count = %s WHERE id = %s", (chunks, INDEX_ID))
        for table in ("chunks", "chunk_vectors_384", "keyword_postings", "index_words"):
            c.execute(f"ANALYZE {table}")
    save({"chunks": chunks, "approximate index": built, "seconds": seconds})


def ask_combined(args):
    with database() as c:       # the approximate index stays; this only decides whether it is used
        c.execute("UPDATE indexes SET ann_index = %s WHERE id = %s", (not args.exact, INDEX_ID))
    own, combined, ms = {}, {}, []
    with stack.service() as client:
        for name in public_data.names("all"):
            saved = json.loads((public_data.CACHE / "run" / f"{name}.json").read_text())
            single = build(client, saved["kb_id"], INDEX)["id"]
            questions = public_data.load(name)[1]
            questions = questions[:: max(1, len(questions) // QUESTIONS)][:QUESTIONS]
            for index_id, scores in ((single, own), (INDEX_ID, combined)):
                scores[name] = []
                for q in questions:
                    hits = ask(client, {"index_id": index_id, "query": q["text"], "k": 50})["hits"]
                    ranked = [d for h in hits for d in saved["documents"].get(h["document_id"], ["another set"])]
                    scores[name].append(score(ranked, q["gold"], q.get("exclude") or ())["ndcg@10"])
            ms += [ask(client, {"index_id": INDEX_ID, "query": q["text"]})["timings_ms"] for q in questions]
    loss = mean_interval([np.subtract(combined[n], own[n]) for n in own])
    save({"exact search" if args.exact else "approximate search": {"questions": sum(map(len, own.values())),
          "ndcg@10, each set alone": round(float(np.mean([np.mean(v) for v in own.values()])), 4),
          "ndcg@10, all in one index": round(float(np.mean([np.mean(v) for v in combined.values()])), 4),
          "change": [round(x, 4) for x in loss],
          "change per set": {n: round(float(np.mean(np.subtract(combined[n], own[n]))), 3) for n in own},
          "timings_ms": {stage: percentiles([m[stage] for m in ms]) for stage in ms[0]}}})


def delete(_):
    from quarry.ingest.ann import ann_index_name
    with database() as c:
        c.execute(f"DROP INDEX IF EXISTS {ann_index_name(INDEX_ID)}")
        c.execute("DELETE FROM indexes WHERE id = %s", (INDEX_ID,))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "ask", "delete"))
    parser.add_argument("--exact", action="store_true", help="ask without the approximate index")
    args = parser.parse_args()
    {"build": build_combined, "ask": ask_combined, "delete": delete}[args.command](args)


if __name__ == "__main__":
    main()
