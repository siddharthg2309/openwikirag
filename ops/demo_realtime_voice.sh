#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^openwikirag-realtime-[A-Za-z0-9_-]+$ ]]; then
  printf 'Usage: %s openwikirag-realtime-NAME\n' "$0" >&2
  exit 2
fi
project_name=$1
export OPENWIKIRAG_API_PORT=${OPENWIKIRAG_REALTIME_API_PORT:-28180}
export OPENWIKIRAG_POSTGRES_PORT=${OPENWIKIRAG_REALTIME_POSTGRES_PORT:-25532}
export OPENWIKIRAG_REDIS_PORT=${OPENWIKIRAG_REALTIME_REDIS_PORT:-26481}
export OPENWIKIRAG_QDRANT_HTTP_PORT=${OPENWIKIRAG_REALTIME_QDRANT_HTTP_PORT:-26433}
export OPENWIKIRAG_QDRANT_GRPC_PORT=${OPENWIKIRAG_REALTIME_QDRANT_GRPC_PORT:-26434}
export OPENWIKIRAG_ENVIRONMENT=development
export OPENWIKIRAG_AUTH_MODE=local
export OPENWIKIRAG_OBJECT_STORAGE_BACKEND=filesystem
export OPENWIKIRAG_GRAPH_ENABLED=false
export OPENWIKIRAG_WIKI_GENERATION_MODEL=
export OPENWIKIRAG_WIKI_GENERATION_MODEL_DIGEST=
export OPENWIKIRAG_DENSE_EMBEDDING_MODEL=
export OPENWIKIRAG_DENSE_EMBEDDING_MODEL_DIGEST=

compose=(docker compose --project-name "$project_name")
cleanup() {
  local status=$?
  "${compose[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

"${compose[@]}" up --detach --build postgres redis qdrant
"${compose[@]}" up --build migrate
"${compose[@]}" up --detach api worker

for attempt in {1..60}; do
  if curl --fail --silent "http://127.0.0.1:${OPENWIKIRAG_API_PORT}/healthz" >/dev/null; then
    uv run --no-sync python ops/realtime_voice_demo.py \
      --base-url "http://127.0.0.1:${OPENWIKIRAG_API_PORT}"
    exit 0
  fi
  sleep 1
done
printf 'Realtime demo API did not become healthy.\n' >&2
exit 1
