"""Which embedders fit a 50 ms budget on real Railway hardware?

The overall bar is 100 ms end-to-end. The hybrid RRF query measured 3-6 ms colocated, so
the embedder gets ~50 ms and everything else is rounding.

This matters because the quality ranking and the latency ranking disagree:

    gte-base   109M  R@600w 0.85  R@5 0.90   <- currently shipped, 22 ms
    Qwen3-0.6B 596M  R@600w 0.93  R@5 0.93   <- the one that MATCHED text-embedding-3-small
    (openai 3-small        0.93       0.93   ~115 ms us-east, plus rate limits and p95 tail)

Qwen3 is the quality answer. Whether it is affordable is what this measures.

Every timing here has the container thread fix applied — without it gte-base measured
1,678 ms because torch sized its pool from the host's 48 cores inside a small cgroup.
"""
from __future__ import annotations

import json
import os
import time

from quarry.adapters import embedders  # noqa: F401
from quarry.adapters.base import EMBEDDERS

BUDGET_MS = float(os.environ.get("EMBED_BUDGET_MS", "50"))
MODELS = os.environ.get("EMBED_MODELS", "bge-small,gte-base,qwen3-0.6b").split(",")

QUERIES = [
    "What ambient temperature range is allowed for battery charging?",
    "How long should the battery be charged on initial startup?",
    "What should the operator do after BAD READ, and what happens if reading repeatedly fails?",
    "Which report resets the transaction totals for the next day?",
    "A technician must select one mobile provider, connect a FAT32 USB key and install a "
    "32 GB MicroSD card. What separate setup requirements must be retained for each task?",
]


def pct(vals, p):
    vals = sorted(vals)
    return vals[min(int(len(vals) * p), len(vals) - 1)]


def main() -> None:
    import torch
    print("=" * 78, flush=True)
    print(f"EMBEDDER LATENCY vs {BUDGET_MS:.0f} ms BUDGET — Railway container", flush=True)
    print(f"host reports {os.cpu_count()} cores; torch capped to "
          f"{torch.get_num_threads()} after load", flush=True)
    print("=" * 78, flush=True)
    hdr = (f"{'model':14s} {'dim':>5s} | {'cold':>8s} {'p50':>8s} {'p95':>8s} {'max':>8s} | "
           f"{'batch8/q':>9s} | {'verdict':>8s}")
    print(hdr); print("-" * len(hdr), flush=True)

    rows = []
    for name in MODELS:
        name = name.strip()
        try:
            e = EMBEDDERS.create(name)
        except Exception as exc:                                  # noqa: BLE001
            print(f"{name:14s} LOAD FAILED {type(exc).__name__}: {str(exc)[:60]}", flush=True)
            continue

        t0 = time.perf_counter()
        e.encode([QUERIES[0]], is_query=True)
        cold = (time.perf_counter() - t0) * 1000
        print(f"  (torch threads now {torch.get_num_threads()})", flush=True)

        for _ in range(3):
            e.encode([QUERIES[0]], is_query=True)

        single = []
        for _ in range(6):
            for q in QUERIES:
                t = time.perf_counter()
                e.encode([q], is_query=True)
                single.append((time.perf_counter() - t) * 1000)

        b8 = []
        for _ in range(4):
            batch = (QUERIES * 2)[:8]
            t = time.perf_counter()
            e.encode(batch, is_query=True)
            b8.append((time.perf_counter() - t) * 1000 / 8)

        p50, p95, mx = pct(single, .5), pct(single, .95), max(single)
        ok = p95 < BUDGET_MS
        rows.append({"model": name, "dim": e.dim, "cold_ms": round(cold, 1),
                     "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
                     "max_ms": round(mx, 2), "batch8_per_query_ms": round(pct(b8, .5), 2),
                     "fits_budget": ok})
        print(f"{name:14s} {e.dim:5d} | {cold:8.0f} {p50:8.2f} {p95:8.2f} {mx:8.2f} | "
              f"{pct(b8, .5):9.2f} | {'PASS' if ok else 'FAIL':>8s}", flush=True)

    print("\n" + "=" * 78, flush=True)
    fits = [r for r in rows if r["fits_budget"]]
    if fits:
        best = max(fits, key=lambda r: r["dim"])   # largest model that still fits
        print(f"LARGEST MODEL INSIDE {BUDGET_MS:.0f} ms: {best['model']} "
              f"({best['dim']}d, p95 {best['p95_ms']} ms)", flush=True)
    for r in rows:
        if not r["fits_budget"]:
            print(f"OVER BUDGET: {r['model']} p95 {r['p95_ms']} ms "
                  f"-> needs TEI (Rust, dynamic batching) or int8/ONNX", flush=True)
    print("\nNOTE: end-to-end = embedder + ~3-6 ms hybrid query. Budget the embedder at "
          "<=50 ms\n      and the whole retrieval lands comfortably under 100 ms.", flush=True)

    print("\n===RESULTS_JSON===", flush=True)
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
