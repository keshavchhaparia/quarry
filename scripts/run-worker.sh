#!/bin/zsh
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
export QUARRY_ROLE=worker
export QUARRY_ENV="${QUARRY_ENV:-local}"
exec .venv/bin/python -m quarry.cli worker
