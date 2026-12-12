# AI影片製作軟體 — Windows 啟動腳本
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

$HostAddr = if ($env:HOST) { $env:HOST } else { "0.0.0.0" }
$Port = if ($env:PORT) { $env:PORT } else { "7860" }
$Uvicorn = "$RootDir\venv\Scripts\uvicorn.exe"

if (-not (Test-Path $Uvicorn)) {
    Write-Host "[錯誤] 尚未建立虛擬環境，請先執行 .\install.ps1" -ForegroundColor Red
    exit 1
}

Write-Host "正在啟動 AI影片製作軟體 WebUI -> http://${HostAddr}:${Port}" -ForegroundColor Cyan
& $Uvicorn webui.app:app --host $HostAddr --port $Port
