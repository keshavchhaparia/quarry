"""Retrieve latency on the first query after an idle gap, against a running API.

Run once with the API started with QUARRY_KEEPWARM_INTERVAL_S=0 (off) and once with the
default 5 (on). Each trial idles IDLE_S seconds, then sends one retrieve and records the
server's embed time and total, plus the client round trip. A few back-to-back queries
first give the warm baseline.

The keep-warm timer (QUARRY_KEEPWARM_INTERVAL_S) was built on a research branch and is not
in this repository, so here only the "off" run applies: it shows the idle slowdown itself.

    PYTHONPATH=. uv run python experiments/latency/keepwarm_idle.py <label> [idle_s] [trials]
    (API at QUARRY_E2E_URL, default http://127.0.0.1:18080; token QUARRY_E2E_TOKEN; kb QUARRY_E2E_KB)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("QUARRY_E2E_URL", "http://127.0.0.1:18080")
TOKEN = os.environ.get("QUARRY_E2E_TOKEN", "local-e2e-token")
KB = os.environ.get("QUARRY_E2E_KB", "0ec2f02f-22a1-4e4f-b753-faac6a0f5a9d")
OUT = Path(__file__).parents[1] / "ablation" / "results" / "keepwarm.json"
QUERIES = ["my AC is blowing warm air", "how often should I change the filter",
           "the outdoor unit is making a loud noise", "what does error code E4 mean",
           "can I get a technician visit this week", "water is leaking from the indoor unit"]


def retrieve(q: str) -> dict:
    req = urllib.request.Request(f"{URL}/v1/retrieve", method="POST",
                                 data=json.dumps({"kb_id": KB, "query": q, "k": 5}).encode(),
                                 headers={"Authorization": f"Bearer {TOKEN}",
                                          "Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.loads(r.read())
    return {**body["timings_ms"], "client": round((time.perf_counter() - t0) * 1000, 1)}


def summary(rows: list[dict]) -> dict:
    out = {}
    for key in ("embed", "total", "client"):
        v = sorted(r[key] for r in rows)
        out[key] = {"p50": round(statistics.median(v), 1), "max": round(v[-1], 1),
                    "mean": round(statistics.mean(v), 1)}
    return out


def main(label: str, idle_s: float, trials: int) -> None:
    for q in QUERIES:                                   # warm baseline, back to back
        retrieve(q)
    warm = [retrieve(q) for q in QUERIES * 2]
    after_idle = []
    for i in range(trials):
        time.sleep(idle_s)
        after_idle.append(retrieve(QUERIES[i % len(QUERIES)]))
        print(label, i, after_idle[-1], flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[label] = {"idle_s": idle_s, "trials": trials, "warm": summary(warm),
                  "after_idle": summary(after_idle), "rows": after_idle}
    OUT.write_text(json.dumps(res, indent=1))
    print(label, "warm", res[label]["warm"], "after idle", res[label]["after_idle"])


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 30.0,
         int(sys.argv[3]) if len(sys.argv) > 3 else 8)
