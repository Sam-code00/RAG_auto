#!/bin/bash
set -e

echo "=== SMART Assistant MCP Backend ==="
echo "OLLAMA_HOST=${OLLAMA_HOST}"
echo "Data dir: /app/data"
echo ""

echo "Waiting for Ollama..."
until python -c "
import urllib.request, sys
try:
    urllib.request.urlopen('${OLLAMA_HOST}', timeout=3)
except Exception:
    sys.exit(1)
" 2>/dev/null; do
    sleep 2
done
echo "Ollama is ready."

echo "Starting MCP API on port 9100..."
python mcp_api.py &
MCP_PID=$!

sleep 3

echo "Starting Pipelines server on port 9099..."
export PIPELINES_DIR=/app/pipeline
export PIPELINES_API_KEY="0p3n-w3bu!"
export MCP_BACKEND_URL="http://localhost:9100"
cd /app/pipelines-server
exec uvicorn main:app --host 0.0.0.0 --port 9099 --forwarded-allow-ips '*'