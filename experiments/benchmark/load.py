"""How the service holds up when several callers ask at once.

    python load.py --set wixqa --clients 1,4,12 [--api-env NAME=VALUE]

Each client sends its next question as soon as the last answer arrives, which is far harder than the
same number of live calls. Times are what the client sees, on this machine, over HTTP.
"""
from __future__ import annotations

import argparse
import threading
import time

import httpx

import public_data
import stack
from bench import INDEX, build, upload
from scoring import percentiles

SECONDS = 8


def burst(url, body, texts, clients):
    """(milliseconds per request, requests per second) with this many clients."""
    ms, stop = [], time.perf_counter() + SECONDS

    def ask_until_done(n):
        with httpx.Client(base_url=url, timeout=60, headers={"Authorization": f"Bearer {stack.TOKEN}"}) as client:
            while time.perf_counter() < stop:
                t0 = time.perf_counter()
                client.post("/v1/retrieve", json={**body, "query": texts[n % len(texts)]}).raise_for_status()
                ms.append((time.perf_counter() - t0) * 1000)
                n += clients

    threads = [threading.Thread(target=ask_until_done, args=(n,)) for n in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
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
