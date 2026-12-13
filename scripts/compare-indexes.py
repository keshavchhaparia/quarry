"""Compare indexes on retrieval quality, AT MATCHED CONTEXT VOLUME.

Matched context is the whole point. A sufficiency judge given more text finds the answer
more often for reasons that have nothing to do with the retriever, so any comparison that
comes out ahead while sending more context has measured volume, not quality. We were
caught by this twice:

  * A hosted platform's baseline sent 5.8x our context, and we compared the scores anyway.
  * Parent-child "won" by +0.047 while sending 3x the context. At matched volume the
    plain baseline beat it, 0.9064 to 0.8801.

So this reports the context each arm actually spent, and sweeps k on the reference index
so a like-for-like point exists rather than being assumed.

Usage:
  set -a && source .env && set +a
  PYTHONPATH=. python scripts/compare-indexes.py 'x::%' --reference x::recursive_baseline
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import statistics as st
import sys

import numpy as np

from quarry.adapters import chunkers, embedders, parsers      # noqa: F401  registers adapters
from quarry.adapters.base import EMBEDDERS
from quarry.db import conn
from quarry.retrieval.query import retrieve

PROMPT = """You are grading a RETRIEVAL system, not an answer generator.

QUESTION: {q}

EXPECTED ANSWER: {a}

RETRIEVED CONTEXT:
{ctx}

Could a competent assistant produce the expected answer using ONLY the retrieved context
above? The answer need not appear verbatim — some expected answers are DERIVED (applying a
rule, doing arithmetic, comparing two figures). What matters is whether every fact needed
is present in the context.

Grade:
  2 = fully sufficient; every needed fact is present
  1 = partially sufficient; some needed facts present, at least one missing
  0 = insufficient; the context does not support the answer

Return JSON: {{"grade": 0|1|2, "missing": "<what was missing, or empty>"}}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", help="SQL LIKE pattern over index names, e.g. 'x::%%'")
    ap.add_argument("--golden", default="eval/goldensets/golden.jsonl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reference", help="index to sweep k on, to build a matched-context curve")
    ap.add_argument("--sweep", default="3,5,8,12", help="k values for the reference sweep")
    ap.add_argument("--judge", default="gpt-4.1-mini")
    ap.add_argument("--weight", type=float, default=0.5)
    args = ap.parse_args()

    from openai import OpenAI
    judge = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=45.0, max_retries=2)

    golden = [json.loads(l) for l in pathlib.Path(args.golden).read_text().splitlines() if l.strip()]
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT id,name,embedding_dim,embedder_name FROM indexes "
                    "WHERE status='ready' AND name LIKE %s ORDER BY name", (args.pattern,))
        idxs = [dict(r) for r in cur.fetchall()]
    if not idxs:
        print(f"no ready indexes matching {args.pattern!r}")
        return 1

    pools: dict = {}
    vec_cache: dict = {}

    def score(idx: dict, k: int) -> tuple[float, int, float]:
        name = idx["embedder_name"]
        if name not in pools:
            e = EMBEDDERS.create(name)
            e.encode(["warm"], is_query=True)
            pools[name] = e
        emb = pools[name]

        # Embed every query UP FRONT, single-threaded and batched, then thread only the
        # judge calls.
        #
        # Calling encode() from the worker threads crashes: gte-base and bge-small
        # segfaulted on the lazy first load (exit 139, no traceback), and Qwen3 died
        # inside Metal with "failed assertion _status < MTLCommandBufferStatusCommitted"
        # (exit 134). torch's MPS command buffer is not safe to drive from several
        # threads. Batching here is also simply faster than 171 single-query encodes.
        if name not in vec_cache:
            vec_cache[name] = emb.encode([c["q"] for c in golden], is_query=True)
        qvecs = vec_cache[name]

        def one(pair):
            i, case = pair
            hits, _ = retrieve(index_id=str(idx["id"]), embedding_dim=idx["embedding_dim"],
                               query_text=case["q"], query_vector=np.asarray(qvecs[i]),
                               k=k, hybrid_weight=args.weight)
            ctx = "\n\n---\n\n".join(h.content for h in hits) or "(nothing retrieved)"
            try:
                r = judge.chat.completions.create(
                    model=args.judge, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user",
                               "content": PROMPT.format(q=case["q"], a=case["a"], ctx=ctx)}])
                return int(json.loads(r.choices[0].message.content).get("grade", -1)), len(ctx)
            except Exception:                                      # noqa: BLE001
                return -1, len(ctx)
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(one, enumerate(golden)))
        ok = [g for g, _ in res if g >= 0]
        return (sum(ok) / (2 * max(len(ok), 1)),
                sum(1 for g in ok if g == 2),
                st.mean([c for _, c in res]))

    rows = []
    for idx in idxs:
        s, f, cl = score(idx, args.k)
        rows.append((idx["name"], args.k, s, f, cl))
        print(f"  {idx['name']:<30} k={args.k:<3} {s:.4f}  full={f:>3}/{len(golden)}  ctx={cl:>7.0f}c",
              flush=True)

    if args.reference:
        ref = next((i for i in idxs if i["name"] == args.reference), None)
        if ref is None:
            print(f"\nreference {args.reference!r} not in the matched set")
        else:
            print(f"\nk-sweep on {args.reference} — read every row above against the row here "
                  f"with the CLOSEST context, not against k={args.k}:")
            for k in [int(x) for x in args.sweep.split(",")]:
                s, f, cl = score(ref, k)
                rows.append((f"{ref['name']} (k={k})", k, s, f, cl))
                print(f"  {ref['name']:<30} k={k:<3} {s:.4f}  full={f:>3}/{len(golden)}  ctx={cl:>7.0f}c",
                      flush=True)

    print("\nBY CONTEXT SPENT (the only ordering that means anything):")
    for n, k, s, f, cl in sorted(rows, key=lambda r: r[4]):
        print(f"  {cl:>7.0f}c   {s:.4f}   {n} (k={k})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
