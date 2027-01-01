#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export AELOS_ROBOT="${AELOS_ROBOT:-lemon@192.168.0.111}"
ssh -O check -S /tmp/aelos_ssh.sock "$AELOS_ROBOT"
kg=/opt/anaconda3/envs/smalltalk-kg/bin/python
voice=/opt/anaconda3/envs/aelos-qwen-asr/bin/python
url=http://127.0.0.1:8765/health
curl -fsS --max-time 4 http://127.0.0.1:11434/api/version >/dev/null
if ! curl -fs --max-time 3 "$url" >/dev/null; then
    "$kg" -u memory/kg_server.py &
    server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null || true' EXIT
    for i in {1..30}; do
        kill -0 "$server_pid"
        if curl -fs --max-time 2 "$url" >/dev/null; then break; fi
        sleep 1
    done
fi
curl -fsS --max-time 4 "$url" | "$kg" -c 'import json,sys; v=json.load(sys.stdin); print("Memory database:",v["longterm"]); sys.exit(v.get("memory")!="aelos-field-v2")'
"$voice" -u dialogue/local_conversation_kg.py "$@"
