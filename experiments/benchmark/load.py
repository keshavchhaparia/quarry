"""How the service holds up when several callers ask at once.

    python load.py --set wixqa --clients 1,4,12 [--api-env NAME=VALUE]

Each client sends its next question as soon as the last answer arrives, which is far harder than the
same number of live calls. Times are what the client sees, on this machine, over HTTP.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import httpx

import public_data
import stack
from bench import INDEX, build, upload
from scoring import percentiles

SECONDS = 8
PROCESSES = 4           # clients in a single Python process slow each other down, and that looks like the service


def _ask_until_done(url, body, texts, starts, first, clients):
    """One client. It asks every `clients`-th question, so that no two ask the same one at once."""
    ms, n = [], first
    with httpx.Client(base_url=url, timeout=60, headers={"Authorization": f"Bearer {stack.TOKEN}"}) as client:
        time.sleep(max(0, starts - time.time()))
        while time.time() < starts + SECONDS:
            t0 = time.perf_counter()
            client.post("/v1/retrieve", json={**body, "query": texts[n % len(texts)]}).raise_for_status()
            ms.append((time.perf_counter() - t0) * 1000)
            n += clients
    return ms


def _clients(url, body, texts, starts, mine, clients):
    with ThreadPoolExecutor(len(mine)) as threads:
        runs = [threads.submit(_ask_until_done, url, body, texts, starts, n, clients) for n in mine]
        return [ms for run in runs for ms in run.result()]


def burst(url, body, texts, clients):
    """(milliseconds per request, requests per second) with this many clients."""
    shares = [list(range(clients))[p::PROCESSES] for p in range(min(PROCESSES, clients))]
    starts = time.time() + 2                                  # time for the processes to be ready
    with ProcessPoolExecutor(len(shares)) as processes:
        runs = [processes.submit(_clients, url, body, texts, starts, share, clients) for share in shares]
        ms = [one for run in runs for one in run.result()]
    return ms, len(ms) / SECONDS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="wixqa")
    parser.add_argument("--clients", default="1,4,12")
    parser.add_argument("--api-env", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    docs, questions = public_data.load(args.set)
    texts = [q["text"] for q in questions]
    with stack.service(dict(pair.split("=", 1) for pair in args.api_env)) as client:
        kb_id = upload(client, args.set, docs)["kb_id"]
        body = {"index_id": build(client, kb_id, INDEX)["id"]}
        burst(stack.API, body, texts, 2)                      # warm up
        for clients in map(int, args.clients.split(",")):
            ms, rate = burst(stack.API, body, texts, clients)
            p = percentiles(ms)
            print(f"{args.set} {clients:>3} clients  p50 {p['p50']:.0f}  p95 {p['p95']:.0f} ms  {rate:.0f}/s", flush=True)


if __name__ == "__main__":
    main()
