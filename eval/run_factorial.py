"""Settle the three unproven retrieval features on a real golden set.

    1. hybrid_weight   — equal-weight RRF measured 11-18% WORSE than dense-only on FiQA.
                         What is the right value on a real KB? 0.25 is currently a guess.
    2. contextual      — implemented, never shown to help on our data.
    3. parent_child    — was dead code until now; never tested at all.

Design
------
hybrid_weight is a QUERY-time parameter, so it sweeps for free. Only contextual x
parent_child change the index, so the whole factorial costs 4 builds:

    4 indexes  x  len(WEIGHTS) weights  =  full grid, 4 builds

Grading
-------
`success_criteria` in this golden set is an ANSWER, not a verbatim span, and some answers
(q107: postcode AB12 3CD -> "123") appear NOWHERE in the source — they are derived from a
rule. So substring matching is wrong. We grade CONTEXT SUFFICIENCY: given the question,
the retrieved chunks and the expected answer, could the answer be derived from those
chunks alone? That is the only thing retrieval can be held responsible for.
"""
from __future__ import annotations

import argparse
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
WEIGHTS = [0.0, 0.1, 0.25, 0.5, 1.0]
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4.1-mini")

VARIANTS = [
    ("base",            {"parent_child": False, "contextual": False}),
    ("parent_child",    {"parent_child": True,  "contextual": False}),
    ("contextual",      {"parent_child": False, "contextual": True}),
    ("both",            {"parent_child": True,  "contextual": True}),
]


def wait_job(c: httpx.Client, job_id: str, label: str, timeout: int = 5400) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"{BASE}/v1/jobs/{job_id}", headers=H)
        if r.status_code == 200:
            j = r.json()
            if j["status"] in ("done", "failed"):
                print(f"    {label}: {j['status']} in {time.time()-t0:.0f}s"
                      + (f" — {(j.get('error') or '')[:160]}" if j.get("error") else ""),
                      flush=True)
                return j
        time.sleep(3)
    raise TimeoutError(f"{label} timed out")


def build_variants(c: httpx.Client, kb_id: str, chunker: str, embedder: str,
                   max_tokens: int) -> dict[str, str]:
    built: dict[str, str] = {}
    for name, enrich in VARIANTS:
        cfg = {
            "chunker": {"name": chunker, "params": {"max_tokens": max_tokens}},
            "embedder": {"name": embedder},
            "enrich": enrich,
            "retrieval": {"hybrid_weight": 0.25, "k": 4, "candidates": 30,
                          "expand_parents": True},
        }
        print(f"  build '{name}' {enrich}", flush=True)
        r = c.post(f"{BASE}/v1/collections/{kb_id}/indexes", headers=H,
                   json={"name": f"factorial::{name}", "config": cfg}).json()
        if r.get("job_id"):
            wait_job(c, r["job_id"], f"build {name}")
        got = c.get(f"{BASE}/v1/indexes/{r['id']}", headers=H).json()
        if got["status"] != "ready":
            print(f"    SKIP '{name}': {got.get('error')}", flush=True)
            continue
        print(f"    {name}: {got['chunk_count']} chunks", flush=True)
        built[name] = got["id"]
    return built


JUDGE_PROMPT = """You are grading a RETRIEVAL system, not an answer generator.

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


def judge_one(client, q: str, a: str, hits: list[dict]) -> dict:
    ctx = "\n\n---\n\n".join(h["content"] for h in hits) or "(nothing retrieved)"
    try:
        r = client.chat.completions.create(
            model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, a=a, ctx=ctx[:12000])}])
        return json.loads(r.choices[0].message.content)
    except Exception as exc:                                   # noqa: BLE001
        return {"grade": -1, "missing": f"judge error: {type(exc).__name__}"}


def evaluate(c: httpx.Client, judge, index_id: str, golden: list[dict],
             weight: float, k: int, workers: int = 4) -> dict:
    """workers stays BELOW the API's DB pool size. Each retrieve holds a pooled
    connection for the duration of the query, so more eval threads than pool slots
    exhausts the pool and the API resets connections mid-run."""
    def one(case):
        data = None
        for attempt in range(3):
            try:
                rr = c.post(f"{BASE}/v1/retrieve", headers=H,
                            json={"index_id": index_id, "query": case["q"], "k": k,
                                  "hybrid_weight": weight})
                if rr.status_code == 200:
                    data = rr.json()
                    break
            except Exception:                                  # noqa: BLE001, PERF203
                pass
            time.sleep(1.5 * (attempt + 1))
        if data is None:
            return {"grade": -1, "ms": 0.0, "kw": 0}
        verdict = judge_one(judge, case["q"], case["a"], data["hits"])
        return {"grade": verdict.get("grade", -1),
                "ms": data["timings_ms"]["total"],
                "kw": sum(1 for h in data["hits"] if h.get("keyword_rank") is not None)}

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, golden))

    ok = [r for r in res if r["grade"] >= 0]
    n = max(len(ok), 1)
    return {
        "n": len(ok),
        "errors": len(res) - len(ok),
        "sufficient": round(sum(1 for r in ok if r["grade"] == 2) / n, 3),
        "partial": round(sum(1 for r in ok if r["grade"] == 1) / n, 3),
        "insufficient": round(sum(1 for r in ok if r["grade"] == 0) / n, 3),
        "score": round(sum(r["grade"] for r in ok) / (2 * n), 4),   # 0..1
        "kw_hits_per_query": round(st.mean(r["kw"] for r in ok), 2),
        "p50_ms": round(st.median(r["ms"] for r in ok), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-id", required=True)
    ap.add_argument("--golden", default=str(pathlib.Path(__file__).parent /
                                            "goldensets/golden.jsonl"))
    ap.add_argument("--chunker", default="docling_hybrid")
    ap.add_argument("--embedder", default="gte-base")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="subset of cases, for a smoke run")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "factorial_results.json"))
    args = ap.parse_args()

    golden = [json.loads(l) for l in pathlib.Path(args.golden).read_text().splitlines() if l.strip()]
    if args.limit:
        golden = golden[: args.limit]
    print(f"golden set: {len(golden)} cases\n")

    from openai import OpenAI
    # timeout+retries are NOT optional: a hung completion with no timeout blocks a
    # worker thread forever, and ThreadPoolExecutor.map waits for all of them.
    # That deadlocked a full run for 69 minutes at 0% CPU.
    judge = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=45.0, max_retries=2)
    c = httpx.Client(timeout=180)

    print("building index variants (4 builds cover the whole grid)")
    built = build_variants(c, args.kb_id, args.chunker, args.embedder, args.max_tokens)
    if not built:
        print("no indexes built"); return 1

    rows = []
    hdr = (f"\n{'variant':14s} {'w':>5s} | {'score':>6s} {'suff':>6s} {'part':>6s} {'insuf':>6s} "
           f"| {'kw/q':>5s} {'p50ms':>7s}")
    print(hdr); print("-" * len(hdr))
    for name, idx in built.items():
        for w in WEIGHTS:
            m = evaluate(c, judge, idx, golden, w, args.k)
            m.update(variant=name, hybrid_weight=w, index_id=idx)
            rows.append(m)
            print(f"{name:14s} {w:5.2f} | {m['score']:6.3f} {m['sufficient']:6.2f} "
                  f"{m['partial']:6.2f} {m['insufficient']:6.2f} | {m['kw_hits_per_query']:5.2f} "
                  f"{m['p50_ms']:7.1f}", flush=True)

    pathlib.Path(args.out).write_text(json.dumps(rows, indent=2))
    best = max(rows, key=lambda r: r["score"])
    print(f"\nBEST: variant={best['variant']} hybrid_weight={best['hybrid_weight']} "
          f"score={best['score']}")
    base = next((r for r in rows if r["variant"] == "base" and r["hybrid_weight"] == 0.0), None)
    if base:
        print(f"vs dense-only baseline ({base['score']}): "
              f"{(best['score']-base['score'])*100:+.1f} points")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
