#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7860}"

if [ ! -x "$ROOT_DIR/venv/bin/uvicorn" ]; then
  echo "[錯誤] 尚未建立虛擬環境，請先執行 ./install.sh"
  exit 1
fi

echo "正在啟動 AI影片製作軟體 WebUI -> http://${HOST}:${PORT}"
exec "$ROOT_DIR/venv/bin/uvicorn" webui.app:app --host "$HOST" --port "$PORT"
