#!/usr/bin/env bash
# Starts only the local Agent API; it does not alter or activate the CV environment.
set -euo pipefail

agent_root="$(cd "$(dirname "$0")" && pwd)"
agent_python="$agent_root/.venv-agent/bin/python"

if [[ ! -x "$agent_python" ]]; then
  echo "Missing .venv-agent. Run: python3 -m venv .venv-agent && .venv-agent/bin/python -m pip install -r requirements-agent.txt" >&2
  exit 1
fi
if [[ ! -f "$agent_root/.env.agent" ]]; then
  echo "Missing .env.agent. Copy .env.agent.example, then set DEEPSEEK_API_KEY and AI4SNOW_CV_PYTHON." >&2
  exit 1
fi

cd "$agent_root"
agent_port="$("$agent_python" -c 'from agent.config import CONFIG; print(CONFIG.server_port)')"
exec "$agent_python" -m uvicorn agent.api:app --host 127.0.0.1 --port "$agent_port"
