#!/bin/zsh
# Smoke the deployed service end to end, including the custom-action call a voice platform makes.
set -u
BASE="${QUARRY_BASE:-https://quarry-api-production.up.railway.app}"
TOKEN=$(grep '^QUARRY_ANSWER_TOKEN=' "$(dirname "$0")/../.env.railway" 2>/dev/null | cut -d= -f2-)
AUTH="Authorization: Bearer ${QUARRY_API_TOKEN:-dev-token}"

print "base: $BASE\n"

print "1. health"
curl -s -m 30 "$BASE/health" | head -c 300; print "\n"

print "\n2. adapters (auth required)"
curl -s -m 30 -H "$AUTH" "$BASE/v1/adapters" | head -c 300; print "\n"

print "\n3. collections"
curl -s -m 30 -H "$AUTH" "$BASE/v1/collections" | head -c 400; print "\n"

print "\n4. Custom-action call — exactly what a custom action sends"
print "   POST $BASE/answer?t=<token>"
KB="${EVAL_COLLECTION_ID:-e23b8c68-b05b-457b-b1a6-1b1dc35e5a24}"
curl -s -m 60 -X POST "$BASE/answer?t=$TOKEN" \
  -H 'Content-Type: application/json' \
  -d "{\"query\":\"What ambient temperature range is allowed for battery charging?\",\"top_k\":\"5\",\"kb_id\":\"$KB\",\"custom_action_id\":\"action_smoke\"}" \
  | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin)
except Exception:
    sys.stdin.seek(0) if hasattr(sys.stdin,'seek') else None
    print('  non-JSON response'); raise SystemExit
if 'detail' in d:
    print('  ERROR:', d['detail']); raise SystemExit
print(f\"  chunks={d['chunk_count']}  retrieval_ms={d['retrieval_ms']}  index={d['index_id'][:8]}\")
print('  context preview:', d['context'][:220].replace(chr(10),' '))
"

print "\n5. rejects a bad token"
curl -s -m 30 -o /dev/null -w "   HTTP %{http_code} (expect 401)\n" -X POST "$BASE/answer?t=wrong" \
  -H 'Content-Type: application/json' -d '{"query":"x","kb_id":"y"}'
