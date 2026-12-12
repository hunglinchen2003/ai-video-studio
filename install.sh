#!/usr/bin/env bash
set -euo pipefail

# AI影片製作軟體 — Linux / Ubuntu / DGX Spark / macOS 一鍵安裝腳本
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=========================================="
echo "  AI影片製作軟體 - 環境安裝腳本"
echo "=========================================="

# 1. 檢查 Python 3.10+
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[錯誤] 找不到 python3，請先安裝 Python 3.10 以上版本。"
  exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$("$PYTHON_BIN" -c 'import sys; print(1 if sys.version_info >= (3, 10) else 0)')"
echo "[1/5] 偵測到 Python $PY_VER ($PYTHON_BIN)"
if [ "$PY_OK" != "1" ]; then
  echo "[錯誤] 需要 Python 3.10 以上版本，目前為 $PY_VER。"
  exit 1
fi

# 2. 檢查 ffmpeg 與系統中文字型
echo "[2/5] 檢查系統工具 (ffmpeg / ffprobe / 中文字型)..."
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "      尚未安裝 ffmpeg，嘗試透過 apt 安裝 (需要 sudo 權限)..."
    sudo apt-get update
    sudo apt-get install -y ffmpeg python3-venv fonts-noto-cjk
  elif command -v brew >/dev/null 2>&1; then
    echo "      尚未安裝 ffmpeg，嘗試透過 Homebrew 安裝..."
    brew install ffmpeg
  else
    echo "[警告] 未偵測到 ffmpeg，請手動安裝 ffmpeg 與 ffprobe 後再啟動。"
  fi
else
  echo "      ffmpeg 已安裝: $(ffmpeg -version | head -n 1)"
fi

# 3. 建立虛擬環境並安裝 Python 相依套件
echo "[3/5] 建立 Python 虛擬環境 (venv) 並安裝相依套件..."
if [ ! -d "$ROOT_DIR/venv" ]; then
  "$PYTHON_BIN" -m venv "$ROOT_DIR/venv"
fi
"$ROOT_DIR/venv/bin/pip" install --upgrade pip wheel
"$ROOT_DIR/venv/bin/pip" install -r "$ROOT_DIR/requirements-webui.txt"

# 4. 建立資料夾與預設設定檔
echo "[4/5] 初始化資料夾與 config.json..."
mkdir -p "$ROOT_DIR/outputs" "$ROOT_DIR/Songs" "$ROOT_DIR/user_images" "$ROOT_DIR/.mp"

if [ ! -f "$ROOT_DIR/config.json" ]; then
  cp "$ROOT_DIR/config.example.json" "$ROOT_DIR/config.json"
  # 自動偵測系統中文字型
  DETECTED_FONT=""
  for f in \
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc" \
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" \
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc" \
    "/System/Library/Fonts/PingFang.ttc"; do
    if [ -f "$f" ]; then
      DETECTED_FONT="$f"
      break
    fi
  done
  if [ -n "$DETECTED_FONT" ]; then
    "$ROOT_DIR/venv/bin/python" -c "
import json
p = 'config.json'
d = json.load(open(p, encoding='utf-8'))
d['font'] = '$DETECTED_FONT'
json.dump(d, open(p, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
"
    echo "      已自動設定字幕字型: $DETECTED_FONT"
  fi
  echo "      已建立 config.json（可稍後於 WebUI 頁面直接修改設定）"
else
  echo "      已存在 config.json，保留原設定。"
fi

chmod +x "$ROOT_DIR/start.sh" "$ROOT_DIR/deploy/install-systemd.sh" 2>/dev/null || true

# 5. 完成提示
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1")"
echo ""
echo "[5/5] 安裝完成！"
echo "------------------------------------------"
echo "  前景啟動 WebUI："
echo "    ./start.sh"
echo ""
echo "  安裝為開機自動啟動背景服務 (Linux systemd)："
echo "    ./deploy/install-systemd.sh"
echo ""
echo "  啟動後瀏覽器開啟："
echo "    本機：http://127.0.0.1:7860"
echo "    區網：http://${LAN_IP}:7860"
echo "=========================================="
