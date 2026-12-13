"""Does TEI beat in-process torch for query embedding, on the same Railway hardware?

In-process torch (after the container thread fix) measured:

    bge-small   p95  17 ms   PASS
    gte-base    p95  45 ms   PASS, only 9% inside a 50 ms budget, max touched 50.4
    qwen3-0.6b  p95 100 ms   FAIL (but 28 ms/query at batch-8 — batching is the lever)

TEI should win on two things torch-in-Python cannot:
  * no per-request Python overhead (it is Rust)
  * token-aware DYNAMIC batching that forms batches under sparse traffic, where our
    hand-rolled micro-batching only helps if requests happen to coincide

Both paths are timed here over the same queries, same container, same moment, so the
comparison is not across instances — earlier runs showed real instance-to-instance
variance (34 ms vs 45 ms p95 for the same model).

Concurrency matters as much as p50: a voice fleet issues many single queries at once,
which is exactly where dynamic batching should separate from a per-request model call.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time

import numpy as np

BUDGET_MS = float(os.environ.get("EMBED_BUDGET_MS", "50"))
TEI_URL = os.environ.get("QUARRY_TEI_URL", "http://tei-embeddings.railway.internal:3000")

QUERIES = [
    "What ambient temperature range is allowed for battery charging?",
    "How long should the battery be charged on initial startup?",
    "What should the operator do after BAD READ, and what happens if reading repeatedly fails?",
    "Which report resets the transaction totals for the next day?",
    "A technician must select one mobile provider, connect a FAT32 USB key and install a "
    "32 GB MicroSD card. What separate setup requirements must be retained for each task?",
    "How do the yellow, red and green keys differ while entering information?",
    "What is the specified width of an R40 paper roll?",
    "Where are the SAM and SIM connector modules located?",
]


def pct(v, p):
    v = sorted(v)
    return v[min(int(len(v) * p), len(v) - 1)]


def log(*a):
    print(*a, flush=True)


def wait_for_tei(client, tries: int = 40) -> bool:
    for i in range(tries):
        try:
            r = client.get(f"{TEI_URL}/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:                                      # noqa: BLE001
            pass
        if i == 0:
            log(f"  waiting for {TEI_URL} (first boot downloads the model)...")
        time.sleep(10)
    return False


def main() -> None:
    import httpx
    client = httpx.Client(timeout=30)

    log("=" * 78)
    log(f"TEI vs IN-PROCESS TORCH — same container, {BUDGET_MS:.0f} ms budget")
    log(f"TEI at {TEI_URL}")
    log("=" * 78)

    if not wait_for_tei(client):
        log("TEI never became healthy — is the service deployed and the image a cpu-* tag?")
        log("(default TEI tags are CUDA builds; Railway has no GPUs and they will not start)")
        return
    log("  TEI healthy\n")

    def tei_encode(texts):
        r = client.post(f"{TEI_URL}/v1/embeddings",
                        json={"input": list(texts), "model": "tei"})
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
        return np.asarray([d["embedding"] for d in data], dtype=np.float32)

    # sanity: dimension must match what our indexes were built with
    v = tei_encode([QUERIES[0]])
    log(f"  TEI returns {v.shape[1]}-dim vectors "
        f"({'matches gte-base 768' if v.shape[1] == 768 else 'MISMATCH — indexes would be corrupted'})")

    from quarry.adapters import embedders  # noqa: F401
    from quarry.adapters.base import EMBEDDERS
    local = EMBEDDERS.create("gte-base")
    local.encode(["warm"], is_query=True)
    for _ in range(3):
        local.encode([QUERIES[0]], is_query=True)
        tei_encode([QUERIES[0]])

    rows = []
    hdr = f"{'path':22s} | {'p50':>8s} {'p95':>8s} {'max':>8s} | {'verdict':>8s}"
    log("\n" + hdr); log("-" * len(hdr))

    for label, fn in (("in-process torch", lambda q: local.encode([q], is_query=True)),
                      ("TEI (rust)", lambda q: tei_encode([q]))):
        ts = []
        for _ in range(8):
            for q in QUERIES:
                t = time.perf_counter(); fn(q); ts.append((time.perf_counter() - t) * 1000)
        p50, p95, mx = pct(ts, .5), pct(ts, .95), max(ts)
        rows.append({"path": label, "mode": "single", "p50": round(p50, 2),
                     "p95": round(p95, 2), "max": round(mx, 2), "fits": p95 < BUDGET_MS})
        log(f"{label:22s} | {p50:8.2f} {p95:8.2f} {mx:8.2f} | "
            f"{'PASS' if p95 < BUDGET_MS else 'FAIL':>8s}")

    # Concurrency: many single queries at once. This is the real voice-fleet shape and
    # where TEI's dynamic batching should pull ahead of per-request model calls.
    log(f"\n{'concurrent singles':22s} | {'p50':>8s} {'p95':>8s} | {'agg q/s':>8s}")
    log("-" * 56)
    for label, fn in (("in-process torch", lambda q: local.encode([q], is_query=True)),
                      ("TEI (rust)", lambda q: tei_encode([q]))):
        for workers in (1, 4, 8):
            def timed(q, _f=fn):
                t = time.perf_counter(); _f(q); return (time.perf_counter() - t) * 1000
            work = (QUERIES * 4)[:24]
            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                lat = list(ex.map(timed, work))
            wall = time.perf_counter() - t0
            rows.append({"path": label, "mode": f"conc{workers}",
                         "p50": round(pct(lat, .5), 2), "p95": round(pct(lat, .95), 2),
                         "qps": round(len(work) / wall, 1)})
            log(f"{label + ' x' + str(workers):22s} | {pct(lat,.5):8.2f} {pct(lat,.95):8.2f} | "
                f"{len(work)/wall:8.1f}")

    log("\n" + "=" * 78)
    s_local = next(r for r in rows if r["path"] == "in-process torch" and r["mode"] == "single")
    s_tei = next(r for r in rows if r["path"] == "TEI (rust)" and r["mode"] == "single")
    delta = s_local["p95"] - s_tei["p95"]
    log(f"single-query p95: torch {s_local['p95']} ms -> TEI {s_tei['p95']} ms "
        f"({delta:+.1f} ms, {s_local['p95']/max(s_tei['p95'],0.01):.1f}x)")
    log("NOTE: a sibling service adds ~0.2-1.5 ms of internal network, already included above.")
    print("\n===RESULTS_JSON===", flush=True)
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
