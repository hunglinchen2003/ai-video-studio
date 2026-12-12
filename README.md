# AI影片製作軟體 (AI Video Studio)

一套可自架於地端工作站（Linux / Ubuntu / NVIDIA DGX Spark / macOS / Windows）並支援**區網多台電腦透過瀏覽器連線操作**的 AI 自動影片製作 WebUI。

可串接 **地端 Ollama**、**ComfyUI** 或 **Google Gemini API Key**，支援從主題全自動生成影片，也支援**上傳多張圖片 → AI 看圖寫解說 → 人工審稿修改台詞 → 確認後再合成語音與影片**的完整兩段式工作流，最長可製作 **60 分鐘** 影片。

---

## 核心功能特色

- **繁體中文 WebUI（支援區網遠端連線）**：預設監聽 `0.0.0.0:7860`，手機、筆電或同區網其他電腦直接開瀏覽器即可操作。
- **兩種創作模式**：
  1. **主題自動生成模式**：輸入主題，由 Ollama 自動撰寫腳本、產生圖片或抓圖、合成旁白與字幕。
  2. **AI 看圖解說模式（兩段式審稿）**：上傳多張照片、簡報或圖表 → 選擇 **地端 Ollama 視覺模型**（如 `gemma4:31b`、`qwen3.6:35b`）或 **Google Gemini API Key**（如 `gemini-2.5-flash`）分析圖片並撰寫逐張解說 → **先在畫面上預覽並逐張修改台詞／讓 AI 單張重寫** → 確認無誤後再生成語音與影片，且每張圖的顯示時間精準對齊該張語音長度。
- **圖片不裁切防呆（預設白色外框）**：內建 **5% 白色外框完整保留（`white_frame`）**、黑邊完整保留、滿版裁切三種畫面縮放模式，確保簡報、論文圖表與直橫照片完整呈現不被切邊。
- **6 種畫面素材來源**：
  - ComfyUI（內建 `Qwen-Image 2.1`、`SD 1.5` 與自訂 API Workflow JSON；支援**兩種生圖提示詞模式**：① 另外請 Ollama 依「旁白腳本 + 影片簡介」生成各分鏡專屬視覺提示詞（可指定專用模型與輸出語言）、② 直接以「影片簡介 + 對應旁白腳本段落」當作生圖提示詞，並支援預覽與逐張微調）
  - 自行上傳多張圖片
  - 免費開源圖庫（Openverse / Wikimedia，免 API Key）
  - Pexels（需免費 API Key）
  - Pixabay（需免費 API Key）
  - Nano Banana 2（Google Gemini Image API）
- **支援最長 60 分鐘長影片**：支援最多 360 張圖、500 句旁白、章節分段寫稿、分段 TTS 語音、10 分鐘視窗化 Whisper 自動字幕、自動偵測 NVIDIA `h264_nvenc` 硬體加速與工作即時取消。
- **多元語音與配樂**：內建 Edge-TTS（繁中曉臻／雲哲／曉雨、簡中、英文、日文）與離線 KittenTTS，支援上傳 BGM 背景音樂並調整音量。

---

## 系統需求

| 項目 | 建議規格 |
| :--- | :--- |
| 作業系統 | Ubuntu 22.04 / 24.04（x86_64 或 ARM64 如 DGX Spark）、Debian、macOS、Windows 10/11 |
| Python | **Python 3.10 ～ 3.12** |
| 系統工具 | **FFmpeg & FFprobe**（必要，用於影片合成與硬體編碼） |
| 中文字型 | Linux 建議安裝 `fonts-noto-cjk`（避免中文字幕亂碼） |
| AI 引擎（擇一或並用） | 本機/區網 **Ollama**、本機/區網 **ComfyUI**，或 **Google Gemini API Key** |

---

## 快速安裝流程

### 方法 A：Linux / Ubuntu / DGX Spark / macOS（一鍵安裝）

```bash
# 1. 下載專案
git clone https://github.com/hunglinchen2003/ai-video-studio.git
cd ai-video-studio

# 2. 執行一鍵安裝腳本（自動檢查 ffmpeg、建立 venv、安裝套件與初始化 config.json）
chmod +x install.sh start.sh deploy/install-systemd.sh
./install.sh

# 3. 啟動 WebUI（前景測試）
./start.sh
```

啟動後在瀏覽器開啟：
- 本機：`http://127.0.0.1:7860`
- 同區網其他電腦：`http://<這台電腦的區網IP>:7860`

---

### 方法 B：Windows（PowerShell 一鍵安裝）

1. 先確認已安裝 **Python 3.10～3.12**（安裝時勾選 `Add Python to PATH`）與 **Git**。
2. 安裝 **FFmpeg**（於 PowerShell 執行一次即可，安裝後請重開終端機）：
   ```powershell
   winget install Gyan.FFmpeg
   ```
3. 下載專案並執行安裝：
   ```powershell
   git clone https://github.com/hunglinchen2003/ai-video-studio.git
   cd ai-video-studio
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```
4. 啟動 WebUI：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\start.ps1
   ```
5. 瀏覽器開啟：`http://127.0.0.1:7860`（若需讓區網其他電腦連線，請在 Windows Defender 防火牆允許 TCP `7860` 埠）。

---

### 方法 C：手動逐步安裝（適用所有平台）

如果你想自行掌控每個步驟，可依序執行：

```bash
# 1. 安裝系統依賴（以 Ubuntu / Debian 為例）
sudo apt-get update
sudo apt-get install -y git python3 python3-venv ffmpeg fonts-noto-cjk

# 2. 取得程式碼
git clone https://github.com/hunglinchen2003/ai-video-studio.git
cd ai-video-studio

# 3. 建立虛擬環境並安裝 WebUI 核心套件
python3 -m venv venv
source venv/bin/activate          # Windows 請改用：.\venv\Scripts\Activate.ps1
pip install --upgrade pip wheel
pip install -r requirements-webui.txt

# 4. 建立設定檔與必要資料夾
cp config.example.json config.json
mkdir -p outputs Songs user_images .mp

# 5. 啟動服務（0.0.0.0 代表允許區網其他電腦連入）
uvicorn webui.app:app --host 0.0.0.0 --port 7860
```

---

## Linux 開機自動背景啟動（systemd）

若這台電腦是固定開機的工作站或伺服器（例如 DGX Spark / Ubuntu 主機），建議註冊為系統服務，重開機就會自動在背景啟動：

```bash
cd ai-video-studio
./deploy/install-systemd.sh
```

常用管理指令：

```bash
# 查看運行狀態
sudo systemctl status ai-video-studio.service

# 即時查看日誌
journalctl -u ai-video-studio.service -f

# 重新啟動服務
sudo systemctl restart ai-video-studio.service

# 停止並取消開機自啟
sudo systemctl disable --now ai-video-studio.service
```

若系統有開啟 `ufw` 防火牆，記得放行 `7860` 埠：

```bash
sudo ufw allow 7860/tcp
```

---

## 串接外部 AI 服務設定指南

所有連線位址與 API Key 都可以直接在 WebUI 頁面上填寫並按「儲存設定」（會自動寫入本地 `config.json`，不會上傳到 GitHub）。

### 1. 串接 Ollama（腳本撰寫 & 地端看圖解說）

- **安裝 Ollama（Linux）**：
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```
- **下載推薦模型**：
  ```bash
  # 純文字寫稿 / 兼顧看圖的多模態模型（依顯存大小挑選）
  ollama pull gemma4:31b       # 強推：高畫質看圖解說 + 繁中流暢（大記憶體工作站）
  ollama pull qwen3.6:35b      # 強推：長文寫稿與多模態
  ollama pull qwen2.5vl:7b     # 一般 8~16GB 顯卡適用
  ```
- **如果要讓別台電腦連入這台機器的 Ollama**（監聽 `0.0.0.0:11434`）：
  ```bash
  sudo systemctl edit ollama.service
  ```
  加入以下內容後存檔並重啟 `sudo systemctl restart ollama.service`：
  ```ini
  [Service]
  Environment="OLLAMA_HOST=0.0.0.0:11434"
  ```
- 在 WebUI 的 **Ollama 位址** 填入 `http://127.0.0.1:11434`（同機）或 `http://<工作站IP>:11434`（跨機），點「檢測連線」即可自動載入模型清單。

### 2. 串接 ComfyUI（AI 生圖）

- 啟動 ComfyUI 時加上 `--listen 0.0.0.0 --port 8188` 讓區網與本機 WebUI 皆可呼叫：
  ```bash
  python main.py --listen 0.0.0.0 --port 8188
  ```
- 在 WebUI 的 **ComfyUI 位址** 填入 `http://127.0.0.1:8188`（或 `http://<工作站IP>:8188`）。
- 支援以下 3 種工作流模式：
  - **Qwen-Image 2.1 預設工作流**：需在 ComfyUI 放入 `qwen_image_2.1_int8_convrot.safetensors`、`qwen3vl_8b_int8_convrot.safetensors`、`qwen_image_2.1_vae_bf16.safetensors`。
  - **SD 1.5 預設工作流**：需放入 `v1-5-pruned-emaonly-fp16.safetensors`。
  - **自訂 Workflow API JSON**：可從 ComfyUI 匯出 API 格式 JSON 貼入 WebUI，系統會自動替換正向/負向提示詞與隨機 Seed。

### 3. 使用 Google Gemini API Key（免本地顯卡）

若安裝電腦沒有獨立顯卡，只需到 [Google AI Studio](https://aistudio.google.com/apikey) 取得 API Key：
- 在 WebUI「AI 看圖解說」區塊切換為 **Google Gemini API**，貼上 `AIza...` 開頭的 Key，即可用 `gemini-2.5-flash` / `gemini-2.5-pro` 看圖寫解說。
- 畫面素材也可選用 **Nano Banana 2（Gemini Image API）** 或免費圖庫 **Openverse / Wikimedia**，完全免本機 GPU 也能製作影片。

---

## 操作流程速覽

### 流程 1：AI 看圖解說 → 審稿修改台詞 → 生成影片（推薦）
1. 在 WebUI 上傳多張圖片（可拖曳排序或刪除）。
2. 畫面縮放模式維持預設的 **「白色外框完整保留（5% 白邊不裁切）」**。
3. 選擇視覺模型（地端 Ollama 或 Gemini API）、解說風格（專業科普、簡報演講、學術圖表等）與每張目標秒數。
4. 點擊 **「步驟 1：AI 分析圖片並產生解說草稿」**，等待 AI 逐張讀圖。
5. 在下方 **逐張台詞審稿卡片** 檢查每張圖片對應的解說文字：
   - 可直接手動編輯文字
   - 或輸入修改指示，讓 AI **單張重新改寫**
6. 確認台詞滿意後，點擊 **「步驟 2：確認台詞並生成語音與影片」**，完成後即可直接線上預覽與下載 `.mp4`。

### 流程 2：輸入主題全自動生成影片（ComfyUI 連動旁白與簡介）
1. 輸入影片主題、選擇影片比例（`9:16` / `16:9` / `1:1` / `4:5`）與目標時長（最長 60 分鐘）。
2. （選填）點擊 **「用 Ollama 生成腳本與簡介草稿」**，可預先審閱或修改旁白腳本與影片簡介。
3. 在 ComfyUI 區塊選擇 **提示詞來源模式**：
   - **另外請 Ollama 依「旁白腳本 + 影片簡介」生成各分鏡專屬提示詞**（可獨立挑選生成提示詞的 Ollama 模型與語言）
   - **直接以「影片簡介 + 對應旁白腳本段落」作為 ComfyUI 生圖提示詞**（自然斷句對應各分鏡，適合 Qwen-Image 2.1）
4. （選填）點 **「✨ 預覽／編輯分鏡提示詞」** 先檢查或微調每一張分鏡提示詞，也可點 **「🎨 測試 ComfyUI 生圖」** 直接以目前腳本與簡介測試生圖效果。
5. 點擊開始生成，系統會自動完成寫稿、配圖、配音、Whisper 字幕對齊與影片剪輯。

---

## 專案目錄結構

```text
ai-video-studio/
├── install.sh                  # Linux / macOS 一鍵安裝腳本
├── start.sh                    # Linux / macOS 啟動腳本
├── install.ps1                 # Windows PowerShell 一鍵安裝腳本
├── start.ps1                   # Windows PowerShell 啟動腳本
├── deploy/
│   └── install-systemd.sh      # Linux systemd 背景開機自啟安裝腳本
├── requirements-webui.txt      # WebUI 核心 Python 相依套件
├── config.example.json         # 設定檔範本（安裝時複製為 config.json）
├── webui/
│   ├── app.py                  # FastAPI 後端與任務排程 API
│   └── static/index.html       # 繁體中文單頁式 WebUI 前端
├── src/
│   ├── config.py               # 設定讀寫與預設值管理
│   ├── llm_provider.py         # Ollama 文字生成介面
│   ├── vision_analyzer.py      # 地端 Ollama / Gemini 視覺看圖解說引擎
│   ├── comfyui_client.py       # ComfyUI API 工作流呼叫與生圖模組
│   ├── media_providers.py      # 免費圖庫 / Pexels / Pixabay / Gemini 生圖整合
│   ├── video_pipeline.py       # 長影片分段剪輯、白框縮放、Whisper 字幕、NVENC 輸出
│   └── classes/Tts.py          # Edge-TTS / KittenTTS 分段語音合成
└── tests/                      # 單元測試
```

---

## 常見問題排解

1. **中文字幕顯示成方塊（豆腐字）？**
   - Linux 請安裝中文字型：`sudo apt-get install -y fonts-noto-cjk`，並確認 `config.json` 的 `"font"` 指向有效字型路徑（例如 `/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc`）。
2. **別台電腦連不上 `http://<IP>:7860`？**
   - 確認兩台電腦在同一個區網（LAN），且伺服器端防火牆已放行 TCP `7860` 埠（Linux：`sudo ufw allow 7860/tcp`；Windows：防火牆進階設定新增入站規則 TCP 7860）。
3. **沒有 NVIDIA 顯卡也能跑嗎？**
   - 可以！影片編碼會自動偵測 `h264_nvenc`，若沒有 NVIDIA GPU 會自動回退為 CPU `libx264`；字幕 Whisper 會自動調整為 CPU `int8`；AI 引擎可改用 Gemini API Key 或連線到區網內另一台有顯卡主機的 Ollama / ComfyUI。
4. **如何更新到最新版本？**
   ```bash
   cd ai-video-studio
   git pull
   ./venv/bin/pip install -r requirements-webui.txt
   sudo systemctl restart ai-video-studio.service   # 若有啟用 systemd
   ```

---

## 授權條款與致謝

本專案基於開源專案 [FujiwaraChoki/MoneyPrinterV2](https://github.com/FujiwaraChoki/MoneyPrinterV2) 進行擴充與改寫（新增繁中 WebUI、Ollama/ComfyUI/Gemini 整合、AI 看圖解說兩段式審稿流程、白色外框防裁切與長影片管線），並延續原專案之 **GNU General Public License v3.0 (GPL-3.0)** 授權條款（詳見 [`LICENSE`](LICENSE)）。
