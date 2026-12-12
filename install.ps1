# AI影片製作軟體 — Windows PowerShell 一鍵安裝腳本
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  AI影片製作軟體 - Windows 環境安裝腳本" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. 尋找 Python 3.10+
$PyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $ver = & py -3 -c "import sys; print(1 if sys.version_info >= (3, 10) else 0)" 2>$null
    if ($ver -eq "1") { $PyCmd = @("py", "-3") }
}
if (-not $PyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $ver = & python -c "import sys; print(1 if sys.version_info >= (3, 10) else 0)" 2>$null
    if ($ver -eq "1") { $PyCmd = @("python") }
}
if (-not $PyCmd) {
    Write-Host "[錯誤] 找不到 Python 3.10 以上版本，請先從 https://www.python.org/downloads/ 安裝（勾選 Add Python to PATH）。" -ForegroundColor Red
    exit 1
}
Write-Host "[1/4] 使用 Python: $($PyCmd -join ' ')"

# 2. 檢查 ffmpeg
Write-Host "[2/4] 檢查 ffmpeg..."
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[警告] 找不到 ffmpeg。建議在終端機執行：winget install Gyan.FFmpeg" -ForegroundColor Yellow
    Write-Host "       安裝完成後請重開終端機再啟動 WebUI。" -ForegroundColor Yellow
} else {
    Write-Host "      ffmpeg 已就緒。"
}

# 3. 建立 venv 並安裝相依套件
Write-Host "[3/4] 建立虛擬環境 (venv) 並安裝相依套件..."
if (-not (Test-Path "$RootDir\venv")) {
    if ($PyCmd.Length -eq 2) {
        & $PyCmd[0] $PyCmd[1] -m venv "$RootDir\venv"
    } else {
        & $PyCmd[0] -m venv "$RootDir\venv"
    }
}
& "$RootDir\venv\Scripts\python.exe" -m pip install --upgrade pip wheel
& "$RootDir\venv\Scripts\pip.exe" install -r "$RootDir\requirements-webui.txt"

# 4. 初始化資料夾與 config.json
Write-Host "[4/4] 初始化資料夾與設定檔..."
foreach ($dir in @("outputs", "Songs", "user_images", ".mp")) {
    New-Item -ItemType Directory -Force -Path "$RootDir\$dir" | Out-Null
}
if (-not (Test-Path "$RootDir\config.json")) {
    Copy-Item "$RootDir\config.example.json" "$RootDir\config.json"
    Write-Host "      已建立 config.json（可於 WebUI 頁面修改設定）"
}

Write-Host ""
Write-Host "安裝完成！執行以下指令即可啟動 WebUI：" -ForegroundColor Green
Write-Host "  .\start.ps1" -ForegroundColor White
Write-Host "啟動後瀏覽器開啟：http://127.0.0.1:7860" -ForegroundColor Green
