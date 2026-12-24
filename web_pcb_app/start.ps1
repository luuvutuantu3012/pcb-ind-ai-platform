# Khởi chạy Ứng dụng Phân biệt Lỗi PCB (AOI Inspector) trên cổng 8001
# (Giữ nguyên web so sánh 3 mô hình ở cổng 8000)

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
    Write-Host "Đang build giao diện React (web_pcb_app)..." -ForegroundColor Cyan
    Push-Location (Join-Path $PSScriptRoot "frontend")
    npm install --no-audit --no-fund
    npm run build
    Pop-Location
}

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Green
Write-Host " PCB AOI Inspector (Ứng dụng phân biệt lỗi PCB)" -ForegroundColor Green
Write-Host " Web App:      http://127.0.0.1:8001" -ForegroundColor Cyan
Write-Host " Web So Sánh:  http://127.0.0.1:8000" -ForegroundColor Yellow
Write-Host "=====================================================" -ForegroundColor Green
Write-Host ""

& $Python -m uvicorn web_pcb_app.backend.main:app --host 127.0.0.1 --port 8001
