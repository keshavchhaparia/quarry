"""Fire a reproducible load at the deployed /answer endpoint.

Arrivals are JITTERED on purpose. A tight synchronous burst is the easy case for a
batching pool; the failure mode we are chasing is a request landing in the middle of an
in-flight encode with nothing queued behind it, so the load must have gaps in it.

Every query is tagged so the server-side log lines can be picked out of the stream and
attributed to this run and no other.
"""
import sys, json, urllib.request, concurrent.futures as cf, time, random

TOK, KB, TAG, N, CONC = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
URL = f"https://quarry-api-production.up.railway.app/answer?t={TOK}"
QS = ["ambient temperature range for battery charging", "paper roll restriction requirement",
      "initial startup charging time for a new terminal", "shutdown key sequence on the base",
      "terminal cleaning instructions", "SIM card installation steps",
      "display backlight configuration", "modem connection troubleshooting",
      "full capacity charging duration", "operating humidity limits"]

random.seed(7)                      # same arrival pattern before and after
delays = [random.uniform(0, 0.18) for _ in range(N)]

def one(i):
    time.sleep(delays[i])
    body = json.dumps({"query": f"{TAG} {i:04d} {QS[i % len(QS)]}", "kb_id": KB}).encode()
    r = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        urllib.request.urlopen(r, timeout=45).read()
        return (time.perf_counter() - t) * 1000, None
    except Exception as e:
        return (time.perf_counter() - t) * 1000, type(e).__name__

t0 = time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=CONC) as ex:
    res = list(ex.map(one, range(N)))
fails = [e for _, e in res if e]
print(f"{TAG}: {N} requests at concurrency {CONC} in {time.perf_counter()-t0:.1f}s, "
      f"client-side failures: {len(fails)} {sorted(set(fails)) if fails else ''}")
