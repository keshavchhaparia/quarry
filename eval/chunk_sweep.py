"""Which chunking strategy suits THIS knowledge base?

The premise the adapter pattern was built on: no single chunking fits every corpus. This
sweeps real strategies over one KB and lets the golden set decide, rather than assuming.

Deliberately NOT a "bigger is better" sweep. Bigger chunks dilute the embedding and cost
prefill on every turn; the question is which boundary actually holds an answer for this
content. Some documents want a whole section together, some want a tight paragraph.

Context is held FIXED at k=4 across every strategy, so the comparison is about WHERE the
cuts fall — not about how much text we hand the judge. (A previous run varied k while the
judge truncated at 20k chars, which silently made k=8..32 identical. Don't repeat that.)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import statistics as st
import sys
import time

import httpx

BASE = os.environ.get("QUARRY_URL", "http://127.0.0.1:8080")
H = {"Authorization": f"Bearer {os.environ.get('QUARRY_TOKEN', 'dev-token')}"}
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4.1-mini")

# name -> (chunker, params, enrich). Each is a genuinely different hypothesis about
# where this document's answers live.
STRATEGIES = {
    "structural_raw":    ("docling_hybrid", {"max_tokens": 160}, {}),
    "structural_120w":   ("docling_hybrid", {"max_tokens": 160, "target_words": 120}, {}),
    "structural_200w":   ("docling_hybrid", {"max_tokens": 160, "target_words": 200}, {}),
    "structural_350w":   ("docling_hybrid", {"max_tokens": 160, "target_words": 350}, {}),
    "hierarchical":      ("docling_hierarchical", {}, {}),
    "recursive_200w":    ("recursive", {"max_tokens": 200}, {}),
    "sentence_200w":     ("sentence", {"max_tokens": 200}, {}),
    "structural_200w_pc": ("docling_hybrid", {"max_tokens": 160, "target_words": 200},
                           {"parent_child": True, "parent_multiple": 3}),
}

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


def wait_job(c: httpx.Client, job_id: str, label: str, timeout: int = 2700) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"{BASE}/v1/jobs/{job_id}", headers=H)
        if r.status_code == 200:
            j = r.json()
            if j["status"] in ("done", "failed"):
                return j
        time.sleep(3)
    raise TimeoutError(label)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-id", required=True)
    ap.add_argument("--embedder", default="gte-base")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--hybrid-weight", type=float, default=0.5)
    ap.add_argument("--golden", default=str(pathlib.Path(__file__).parent /
                                            "goldensets/golden.jsonl"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "chunk_sweep.json"))
    ap.add_argument("--reference", type=float, default=None,
                    help="a score to compare against, such as another system's on the same golden set")
    args = ap.parse_args()

    golden = [json.loads(l) for l in pathlib.Path(args.golden).read_text().splitlines() if l.strip()]
    from openai import OpenAI
    judge = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=45.0, max_retries=2)
    c = httpx.Client(timeout=180)

    print(f"golden {len(golden)} cases | k={args.k} fixed across all strategies\n", flush=True)

    built = {}
    for name, (chunker, params, enrich) in STRATEGIES.items():
        cfg = {"chunker": {"name": chunker, "params": params},
               "embedder": {"name": args.embedder},
               "enrich": enrich or {"parent_child": False, "contextual": False},
               "retrieval": {"hybrid_weight": args.hybrid_weight, "k": args.k}}
        r = c.post(f"{BASE}/v1/collections/{args.kb_id}/indexes", headers=H,
                   json={"name": f"sweep::{name}", "config": cfg}).json()
        if r.get("job_id"):
            wait_job(c, r["job_id"], name)
        got = c.get(f"{BASE}/v1/indexes/{r['id']}", headers=H).json()
        if got["status"] != "ready":
            print(f"  {name:22s} BUILD FAILED: {(got.get('error') or '')[:120]}", flush=True)
            continue
        built[name] = got["id"]
        print(f"  {name:22s} {got['chunk_count']:4d} chunks", flush=True)

    hdr = (f"\n{'strategy':22s} {'chunks':>6s} {'avg_w':>6s} {'ctx chars':>10s} | "
           f"{'score':>6s} {'suff':>6s} {'insuf':>6s} | {'vs ref':>9s}")
    print(hdr); print("-" * len(hdr), flush=True)

    rows = []
    for name, idx in built.items():
        def one(case, _i=idx):
            rr = c.post(f"{BASE}/v1/retrieve", headers=H,
                        json={"index_id": _i, "query": case["q"], "k": args.k,
                              "hybrid_weight": args.hybrid_weight})
            if rr.status_code != 200:
                return {"grade": -1, "chars": 0}
            hits = rr.json()["hits"]
            ctx = "\n\n---\n\n".join(h["content"] for h in hits) or "(nothing)"
            try:
                r = judge.chat.completions.create(
                    model=JUDGE_MODEL, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": PROMPT.format(
                        q=case["q"], a=case["a"], ctx=ctx)}])   # NO truncation
                g = int(json.loads(r.choices[0].message.content).get("grade", -1))
            except Exception:                                   # noqa: BLE001
                g = -1
            return {"grade": g, "chars": len(ctx)}

        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(one, golden))
        ok = [r for r in res if r["grade"] >= 0]
        n = max(len(ok), 1)
        meta = c.get(f"{BASE}/v1/indexes/{idx}", headers=H).json()
        score = sum(r["grade"] for r in ok) / (2 * n)
        row = {"strategy": name, "index_id": idx, "chunks": meta["chunk_count"],
               "score": round(score, 4),
               "sufficient": round(sum(1 for r in ok if r["grade"] == 2) / n, 3),
               "insufficient": round(sum(1 for r in ok if r["grade"] == 0) / n, 3),
               "median_ctx_chars": int(st.median(r["chars"] for r in ok)), "n": len(ok)}
        rows.append(row)
        print(f"{name:22s} {row['chunks']:6d} {row['median_ctx_chars']//max(args.k,1)//6:6d} "
              f"{row['median_ctx_chars']:10,d} | {row['score']:6.3f} {row['sufficient']:6.2f} "
              f"{row['insufficient']:6.2f} | "
              f"{'' if args.reference is None else format(score - args.reference, '+.3f'):>9s}", flush=True)

    rows.sort(key=lambda r: -r["score"])
    pathlib.Path(args.out).write_text(json.dumps(rows, indent=2))
    if rows:
        b = rows[0]
        print(f"\nBEST: {b['strategy']} -> {b['score']:.4f} "
              f"({b['chunks']} chunks, {b['median_ctx_chars']:,} chars at k={args.k})")
        if args.reference is not None:
            print(f"vs reference {args.reference}: {b['score'] - args.reference:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
