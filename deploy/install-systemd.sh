#!/usr/bin/env bash
set -euo pipefail

# 安裝為 Linux systemd 開機自動啟動背景服務
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="ai-video-studio"
SERVICE_USER="${SUDO_USER:-$USER}"
SERVICE_GROUP="$(id -gn "$SERVICE_USER")"
PORT="${PORT:-7860}"

if [ ! -x "$ROOT_DIR/venv/bin/uvicorn" ]; then
  echo "[錯誤] 找不到 $ROOT_DIR/venv/bin/uvicorn，請先在專案根目錄執行 ./install.sh"
  exit 1
fi

UNIT_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
echo "正在建立 systemd 服務：$UNIT_FILE"
echo "  User: $SERVICE_USER"
echo "  Dir : $ROOT_DIR"
echo "  Port: $PORT"

sudo tee "$UNIT_FILE" >/dev/null <<EOF
[Unit]
Description=AI影片製作軟體 WebUI (AI Video Studio)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${ROOT_DIR}
ExecStart=${ROOT_DIR}/venv/bin/uvicorn webui.app:app --host 0.0.0.0 --port ${PORT}
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}.service"
sudo systemctl status "${SERVICE_NAME}.service" --no-pager -l

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1")"
echo ""
echo "背景服務已啟動！請開啟：http://${LAN_IP}:${PORT}"
echo "查看日誌：journalctl -u ${SERVICE_NAME}.service -f"
