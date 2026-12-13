#!/bin/zsh
# The first live eval returned 422 on EVERY call because a strict request model rejected
# the provider's body. This proves the endpoint now tolerates every plausible shape and
# never returns a 4xx — mid-conversation, an unhelpful 200 beats an unparseable 422.
set -u
BASE="${QUARRY_BASE:-https://quarry-api-production.up.railway.app}"
TOK=$(grep '^QUARRY_ANSWER_TOKEN=' "$(dirname "$0")/../.env.railway" | cut -d= -f2-)
KB="${EVAL_COLLECTION_ID:-e23b8c68-b05b-457b-b1a6-1b1dc35e5a24}"
Q="What ambient temperature range is allowed for battery charging?"

try () {
  local label="$1" body="$2"
  local code=$(curl -s -m 40 -o /tmp/shape.json -w '%{http_code}' \
      -X POST "$BASE/answer?t=$TOK" -H 'Content-Type: application/json' -d "$body")
  local info=$(python3 -c "
import json
try:
    d=json.load(open('/tmp/shape.json'))
    print(f\"chunks={d.get('chunk_count')} ms={d.get('retrieval_ms')} ctx={d.get('context','')[:44]!r}\")
except Exception as e:
    print('unparseable:', open('/tmp/shape.json').read()[:80])
")
  printf '  %-26s HTTP %s  %s\n' "$label" "$code" "$info"
}

print "payload-shape tolerance against $BASE\n"
try "args at root"        "{\"query\":\"$Q\",\"top_k\":5,\"kb_id\":\"$KB\"}"
try "top_k as string"     "{\"query\":\"$Q\",\"top_k\":\"5\",\"kb_id\":\"$KB\"}"
try "nested under args"   "{\"args\":{\"query\":\"$Q\",\"top_k\":5,\"kb_id\":\"$KB\"}}"
try "nested arguments"    "{\"arguments\":{\"query\":\"$Q\",\"kb_id\":\"$KB\"}}"
try "alt key 'question'"  "{\"question\":\"$Q\",\"kb_id\":\"$KB\"}"
try "no kb_id (fallback)" "{\"query\":\"$Q\"}"
try "extra unknown keys"  "{\"query\":\"$Q\",\"kb_id\":\"$KB\",\"custom_action_id\":\"action_x\",\"call_id\":\"c1\",\"foo\":{\"bar\":1}}"
try "empty body"          "{}"
print "\nevery row must be HTTP 200 — a 4xx here is a broken conversation, not a bad answer"
