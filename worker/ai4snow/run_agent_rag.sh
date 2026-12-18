#!/usr/bin/env bash
# Enables retrieved passages in the configured chat model for this process only.
set -euo pipefail
cd "$(dirname "$0")"
export AI4SNOW_RAG_MODE="${AI4SNOW_RAG_MODE:-local}"
if [[ "$AI4SNOW_RAG_MODE" == local && ! -s .agent_runtime/rag/index.json ]]; then
  echo 'Missing local teaching index. See rag/README.md for build instructions.' >&2
  exit 1
fi
exec ./run_agent_local.sh
