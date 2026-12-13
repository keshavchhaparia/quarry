#!/bin/sh
# One image, two roles — dispatched by QUARRY_ROLE, not by the start command.
#
# quarry-api and quarry-worker deliberately share an image so chunker and embedder code
# cannot drift between the process that BUILDS an index and the one that READS it. The
# roles were previously split by giving each Railway service a different start command,
# which is a footgun: `railway up` applies the repo's railway.json to whichever service
# you target, so deploying the worker silently turned it into a second API. It sat there
# serving uvicorn while the ingest queue backed up and nothing reported an error.
#
# Dispatching inside the container makes that impossible: both services run the same
# command and the env var decides. configure-railway.sh sets QUARRY_ROLE per service.
# There is NO default role — unset must hard-exit (Needle / Ledger).
set -e

if [ -z "${QUARRY_ROLE:-}" ]; then
  echo "FATAL: QUARRY_ROLE must be set to 'api' or 'worker' (no default)." >&2
  exit 1
fi

python -m quarry.cli migrate

case "$QUARRY_ROLE" in
  worker)
    echo "starting role=worker"
    exec python -m quarry.cli worker
    ;;
  api)
    echo "starting role=api"
    exec python -m uvicorn quarry.api.app:app --host 0.0.0.0 --port "${PORT:-8080}"
    ;;
  *)
    echo "FATAL: unknown QUARRY_ROLE='$QUARRY_ROLE' (expected api|worker)" >&2
    exit 1
    ;;
esac
