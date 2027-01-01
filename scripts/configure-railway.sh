#!/bin/zsh
# Configure the two Quarry Railway services.
#
# quarry-api    — public, latency-critical, holds the warm embedder
# quarry-worker — private, parse/chunk/bulk-embed, scales on queue depth
#
# They share the SAME image so chunker/embedder code cannot drift between the process
# that builds an index and the one that reads it.
set -eu
cd "$(dirname "$0")/.."

TOKEN_FILE=".env.railway"

_load_or_mint() {
  local key="$1"
  local val=""
  if [ -f "$TOKEN_FILE" ]; then
    val=$(grep "^${key}=" "$TOKEN_FILE" | cut -d= -f2- || true)
  fi
  if [ -z "$val" ] || [ "$val" = "dev-token" ]; then
    val=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
    if [ -f "$TOKEN_FILE" ] && grep -q "^${key}=" "$TOKEN_FILE"; then
      KEY="$key" VAL="$val" FILE="$TOKEN_FILE" python3 - <<'PY'
import os
from pathlib import Path
key, val, path = os.environ["KEY"], os.environ["VAL"], Path(os.environ["FILE"])
lines = []
for line in path.read_text().splitlines():
    lines.append(f"{key}={val}" if line.startswith(key + "=") else line)
path.write_text("\n".join(lines) + "\n")
PY
    else
      print "${key}=$val" >> "$TOKEN_FILE"
    fi
    print "minted $key -> $TOKEN_FILE" >&2
  fi
  print -r -- "$val"
}

touch "$TOKEN_FILE"
ANSWER_TOKEN=$(_load_or_mint QUARRY_ANSWER_TOKEN)
API_TOKENS=$(_load_or_mint QUARRY_API_TOKENS)

# Shared durable object store: postgres is already attached to both services.
# local=/data/objects is ephemeral and NOT shared — api puts were invisible to worker get().
common=(
  --set 'QUARRY_ENV=production'
  --set 'QUARRY_DATABASE_URL=${{Postgres.DATABASE_URL}}'
  --set 'QUARRY_REDIS_URL=${{Redis.REDIS_URL}}'
  --set 'QUARRY_DB_SCHEMA=quarry'
  # Only for new indexes: each index remembers its own embedder. Set and not left out, because a
  # value already stored on Railway would win over the code's default.
  --set 'QUARRY_DEFAULT_EMBEDDER=granite-small'
  --set 'QUARRY_STORAGE_BACKEND=postgres'
  --set 'QUARRY_LOG_LEVEL=INFO'
  --set 'QUARRY_QUEUE_VISIBILITY_TIMEOUT_S=1800'
  --set 'QUARRY_QUEUE_MAX_ATTEMPTS=5'
  # Cap torch's pool: it sizes from the HOST's cores, and 48 threads in a small cgroup
  # measured 1,796 ms per embed vs 31 ms at 8. This is the whole latency budget.
  --set 'OMP_NUM_THREADS=8'
  --set 'MKL_NUM_THREADS=8'
  --set 'QUARRY_TORCH_THREADS=8'
)

print "configuring quarry-api ..."
railway variables --service quarry-api "${common[@]}" \
  --set 'QUARRY_ROLE=api' \
  --set 'QUARRY_DB_POOL_SIZE=12' \
  --set 'QUARRY_EMBED_WARM_ON_BOOT=true' \
  --set "QUARRY_API_TOKENS=$API_TOKENS" \
  --set "QUARRY_ANSWER_TOKEN=$ANSWER_TOKEN" >/dev/null

print "configuring quarry-worker ..."
railway variables --service quarry-worker "${common[@]}" \
  --set 'QUARRY_ROLE=worker' \
  --set 'QUARRY_DB_POOL_SIZE=6' \
  --set 'QUARRY_EMBED_WARM_ON_BOOT=false' \
  --set 'QUARRY_INGEST_EMBED_BATCH=64' >/dev/null

print "\ndone. Secrets are in $TOKEN_FILE (gitignored) — not printed here."
print "the agent's custom-action URL becomes:"
print "  https://<quarry-api-domain>/answer?t=<QUARRY_ANSWER_TOKEN from $TOKEN_FILE>"
