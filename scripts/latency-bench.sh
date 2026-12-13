#!/bin/zsh
# Measure server-side /answer latency under load, and report percentiles.
#
# Two rules this encodes, both learned the hard way:
#
#   1. NEVER time this service with wall-clock from a laptop. India -> US-East adds
#      600-800ms and varies enough to invent findings; one apparent "2.25s regression"
#      was pure network while the handler itself reported 78ms. The only trustworthy
#      number is the handler's own duration, read back from the service log.
#   2. `railway logs` has no --since and returns ~500 buffered lines before tailing, so
#      the stream must be attached BEFORE traffic starts or the run is unmeasurable.
#
# Usage: scripts/latency-bench.sh <tag> [n=360] [concurrency=12]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
TAG="$1"; N="${2:-360}"; CONC="${3:-12}"
OUT="${TMPDIR:-/tmp}/quarry-bench-$TAG.log"

TOK=$(grep '^QUARRY_ANSWER_TOKEN=' .env.railway | cut -d= -f2-)
KB="${EVAL_COLLECTION_ID:-e23b8c68-b05b-457b-b1a6-1b1dc35e5a24}"

railway logs --service quarry-api > "$OUT" 2>&1 &
LP=$!
sleep 6
python3 "$HERE/latency-load.py" "$TOK" "$KB" "$TAG" "$N" "$CONC"
sleep 10
kill $LP 2>/dev/null; wait $LP 2>/dev/null

python3 - "$OUT" "$TAG" <<'PY'
import sys, re, math
path, tag = sys.argv[1], sys.argv[2]
v = sorted(float(m.group(1)) for l in open(path, errors="ignore")
           if tag in l and (m := re.search(r'([0-9.]+)ms\s*$', l.strip())))
if not v:
    print(f"  no server-side lines captured for {tag}"); raise SystemExit(1)
p = lambda q: v[min(len(v)-1, max(0, math.ceil(q/100*len(v))-1))]
print(f"\n  server-side /answer, tag={tag}, n={len(v)}")
for q in (50, 75, 90, 95, 99):
    print(f"    p{q:<3} {p(q):8.1f} ms")
print(f"    max  {v[-1]:8.1f} ms     mean {sum(v)/len(v):.1f} ms")
over = sum(1 for x in v if x > 100)
print(f"    over 100ms: {over}/{len(v)} ({over/len(v):.1%})")
PY
print "\nalso check avg_batch_size — near 1 under load means the pool is not coalescing:"
curl -s -m 20 "${QUARRY_BASE:-https://quarry-api-production.up.railway.app}/health" \
  | python3 -c "import json,sys; print('   ', json.load(sys.stdin)['embedder_batching'])"
