"""End-to-end proof: collection -> upload -> parse -> build index -> retrieve.

Drives the real HTTP API against a running server and worker, so it exercises Redis,
Postgres, the adapters and the micro-batching pool exactly as production would.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time

import httpx

BASE = "http://127.0.0.1:8080"
H = {"Authorization": "Bearer dev-token"}
# A folder of markdown documents to ingest (source_*/*.md), e.g. a knowledge-base export.
KB = pathlib.Path(os.environ.get("QUARRY_E2E_DOCS", "eval/e2e_docs"))


def wait_job(c: httpx.Client, job_id: str, label: str, timeout: int = 900) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"{BASE}/v1/jobs/{job_id}", headers=H).json()
        if r["status"] in ("done", "failed"):
            print(f"  {label}: {r['status']} in {time.time()-t0:.1f}s"
                  + (f" — {r['error'][:200]}" if r.get("error") else ""))
            return r
        time.sleep(1)
    raise TimeoutError(f"{label} timed out")


def main() -> int:
    c = httpx.Client(timeout=120)

    print("health:", c.get(f"{BASE}/health").json()["status"])
    ad = c.get(f"{BASE}/v1/adapters", headers=H).json()
    print("adapters:", ad["chunkers"], "|", list(ad["embedders"]))

    slug = f"e2e-{int(time.time())}"
    col = c.post(f"{BASE}/v1/collections", headers=H,
                 json={"name": "E2E", "slug": slug}).json()
    kb_id = col["id"]
    print(f"\ncollection {kb_id}")

    files = sorted(KB.glob("source_*/*.md"))[:3]
    print(f"uploading {len(files)} markdown docs ...")
    up = c.post(f"{BASE}/v1/collections/{kb_id}/documents", headers=H,
                files=[("files", (f.name, f.read_bytes(), "text/markdown")) for f in files]).json()
    for d in up:
        if d.get("job_id"):
            wait_job(c, d["job_id"], f"parse {d['filename'][:28]}")

    docs = c.get(f"{BASE}/v1/collections/{kb_id}/documents", headers=H).json()
    print("parsed chars:", {d["filename"][:22]: d["parsed_chars"] for d in docs})
    if any(d["parse_status"] != "ready" for d in docs):
        print("PARSE FAILED", [(d["filename"], d["parse_error"]) for d in docs]); return 1

    # Two indexes over the SAME documents — the whole point of the design.
    built = {}
    for name, chunker, embedder in [("A: docling_hybrid + gte-base", "docling_hybrid", "gte-base"),
                                    ("B: recursive + bge-small", "recursive", "bge-small")]:
        print(f"\nbuilding index {name}")
        idx = c.post(f"{BASE}/v1/collections/{kb_id}/indexes", headers=H, json={
            "name": name,
            "config": {"chunker": {"name": chunker, "params": {"max_tokens": 160}},
                       "embedder": {"name": embedder},
                       "enrich": {"parent_child": False, "contextual": False},
                       "retrieval": {"hybrid_weight": 0.25, "k": 4}},
            "activate_when_ready": chunker == "docling_hybrid",
        }).json()
        if idx.get("job_id"):
            wait_job(c, idx["job_id"], "build")
        got = c.get(f"{BASE}/v1/indexes/{idx['id']}", headers=H).json()
        print(f"  status={got['status']} chunks={got['chunk_count']} "
              f"dim={got['embedding_dim']} build={got.get('build_seconds')}s")
        if got["status"] != "ready":
            print("BUILD FAILED:", got.get("error")); return 1
        built[chunker] = got["id"]

    q = "What is the default escalation rule when a caller asks for a human agent?"
    print(f"\nretrieve via kb_id (active index)\n  q: {q}")
    r = c.post(f"{BASE}/v1/retrieve", headers=H, json={"kb_id": kb_id, "query": q, "k": 3}).json()
    print("  timings_ms:", r["timings_ms"])
    for h in r["hits"]:
        print(f"    score={h['score']:.4f} vrank={h['vector_rank']} krank={h['keyword_rank']} "
              f"| {h['content'][:90].replace(chr(10),' ')}")

    print("\nA/B: same query against each index directly")
    for chunker, idx_id in built.items():
        rr = c.post(f"{BASE}/v1/retrieve", headers=H,
                    json={"index_id": idx_id, "query": q, "k": 3}).json()
        print(f"  {chunker:16s} total={rr['timings_ms']['total']:6.1f}ms "
              f"top={rr['hits'][0]['content'][:70].replace(chr(10),' ') if rr['hits'] else '(none)'}")

    print("\nlatency over 20 warm queries (active index)")
    ts = []
    for _ in range(20):
        rr = c.post(f"{BASE}/v1/retrieve", headers=H,
                    json={"kb_id": kb_id, "query": q, "k": 4}).json()
        ts.append(rr["timings_ms"])
    emb = sorted(t["embed"] for t in ts); qy = sorted(t["query"] for t in ts)
    print(f"  embed p50 {emb[10]:6.2f} ms   query p50 {qy[10]:6.2f} ms   "
          f"total p50 {emb[10]+qy[10]:6.2f} ms")

    print("\nquality report:", c.get(f"{BASE}/v1/collections/{kb_id}/quality", headers=H).json())
    print("\nE2E OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
