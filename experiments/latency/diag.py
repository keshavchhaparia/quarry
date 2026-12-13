"""Why is the embedder 175x slower on Railway than on a laptop?

Hypothesis: NOT architecture. Railway is x86_64 already. The classic containerised-torch
pathology is that torch sizes its thread pool from the HOST's core count while the cgroup
grants the container a fraction of that, so dozens of threads fight over one or two cores.

This prints what the container actually has, then times the same encode at several thread
counts. If thread oversubscription is the cause, 1-2 threads will be dramatically faster
than the default.
"""
from __future__ import annotations

import os
import platform
import time


def cgroup_cpu_limit() -> str:
    # cgroup v2
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
            if quota != "max":
                return f"{int(quota)/int(period):.2f} cores (cgroup v2)"
            return "unlimited (cgroup v2)"
    except Exception:  # noqa: BLE001
        pass
    # cgroup v1
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        return f"{q/p:.2f} cores (cgroup v1)" if q > 0 else "unlimited (cgroup v1)"
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    print("=" * 70, flush=True)
    print("CONTAINER", flush=True)
    print("=" * 70, flush=True)
    print(f"  machine            : {platform.machine()}", flush=True)
    print(f"  platform           : {platform.platform()}", flush=True)
    print(f"  os.cpu_count()     : {os.cpu_count()}   <- what torch sizes its pool from", flush=True)
    try:
        print(f"  sched_getaffinity  : {len(os.sched_getaffinity(0))}", flush=True)
    except Exception:  # noqa: BLE001
        pass
    print(f"  cgroup cpu limit   : {cgroup_cpu_limit()}   <- what we ACTUALLY get", flush=True)

    import torch
    print(f"\n  torch              : {torch.__version__}", flush=True)
    print(f"  torch.get_num_threads(): {torch.get_num_threads()}", flush=True)
    print(f"  OMP_NUM_THREADS env: {os.environ.get('OMP_NUM_THREADS', '(unset)')}", flush=True)
    cfg = torch.__config__.parallel_info()
    print("  parallel_info:", flush=True)
    for line in cfg.strip().splitlines():
        print(f"    {line}", flush=True)

    from sentence_transformers import SentenceTransformer
    print("\n" + "=" * 70, flush=True)
    print("ENCODE TIMING vs THREAD COUNT", flush=True)
    print("=" * 70, flush=True)
    m = SentenceTransformer("thenlper/gte-base")
    q = "What ambient temperature range is allowed for battery charging?"
    m.encode([q], normalize_embeddings=True)  # warm

    for nt in [torch.get_num_threads(), 8, 4, 2, 1]:
        torch.set_num_threads(nt)
        for _ in range(2):
            m.encode([q], normalize_embeddings=True)
        ts = []
        for _ in range(12):
            t = time.perf_counter()
            m.encode([q], normalize_embeddings=True)
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        print(f"  threads={nt:3d} : p50 {ts[6]:8.1f} ms   p95 {ts[11]:8.1f} ms", flush=True)

    # batching, at whatever thread count proved best
    torch.set_num_threads(2)
    print("\n  batched at threads=2:", flush=True)
    for b in (1, 8, 32):
        qs = [q] * b
        m.encode(qs, normalize_embeddings=True)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            m.encode(qs, normalize_embeddings=True)
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        print(f"    batch {b:3d}: {ts[2]:8.1f} ms total = {ts[2]/b:7.2f} ms/query", flush=True)

    # a much smaller model, for comparison
    print("\n  bge-small (33M params vs gte-base 109M), threads=2:", flush=True)
    s = SentenceTransformer("BAAI/bge-small-en-v1.5")
    s.encode([q], normalize_embeddings=True)
    ts = []
    for _ in range(12):
        t = time.perf_counter()
        s.encode([q], normalize_embeddings=True)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    print(f"    p50 {ts[6]:8.1f} ms   p95 {ts[11]:8.1f} ms", flush=True)

    print("\nDIAG_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
