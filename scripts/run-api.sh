#!/bin/zsh
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
export QUARRY_ROLE=api
export QUARRY_ENV="${QUARRY_ENV:-local}"
exec .venv/bin/python -m uvicorn quarry.api.app:app --host 127.0.0.1 --port 8080 --log-level warning
