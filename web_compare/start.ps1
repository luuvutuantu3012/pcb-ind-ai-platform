# Khởi chạy ứng dụng web so sánh 3 mô hình AI (YOLO26n vs YOLOv8n vs D-FINE-n)
# Cách dùng: .\web_compare\start.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Chưa tìm thấy .venv gốc. Đang tự động chạy setup_env.ps1..." -ForegroundColor Cyan
    & (Join-Path $Root "setup_env.ps1")
}

$DistIndex = Join-Path $PSScriptRoot "frontend\dist\index.html"
if (-not (Test-Path $DistIndex)) {
    Write-Host "Đang build giao diện React (web_compare)..." -ForegroundColor Cyan
    Push-Location (Join-Path $PSScriptRoot "frontend")
    npm install --no-audit --no-fund
    npm run build
    Pop-Location
}

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Green
Write-Host " PCB-IND AI Model Comparison Lab" -ForegroundColor Green
Write-Host " Web App:  http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host " API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Green
Write-Host ""

& $Python -m uvicorn web_compare.backend.main:app --host 127.0.0.1 --port 8000
