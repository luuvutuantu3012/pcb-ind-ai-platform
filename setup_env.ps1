<#
.SYNOPSIS
    Xây dựng lại toàn bộ môi trường hoàn chỉnh cho dự án PCB-IND v4
    (Python .venv gốc + CUDA/PyTorch + FastAPI + React/Vite cho cả 2 Web App).

.USAGE
    .\setup_env.ps1
    .\setup_env.ps1 -CleanFrontend   # Xóa node_modules cũ và cài lại sạch hoàn toàn
#>
param(
    [switch]$CleanFrontend
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  PCB-IND v4 — XÂY DỰNG LẠI MÔI TRƯỜNG HOÀN CHỈNH" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Kiểm tra Python và Node.js
Write-Host "`n[1/5] Kiểm tra công cụ hệ thống..." -ForegroundColor Yellow
$pyVer = python --version
$nodeVer = node --version
$npmVer = npm --version
Write-Host "  Python : $pyVer"
Write-Host "  Node.js: $nodeVer (npm $npmVer)"

# 2. Tạo mới .venv thống nhất tại thư mục gốc (kế thừa PyTorch CUDA sẵn có)
Write-Host "`n[2/5] Tạo mới môi trường ảo Python thống nhất (.venv)..." -ForegroundColor Yellow
$VenvDir = Join-Path $Root ".venv"
if (Test-Path $VenvDir) {
    Write-Host "  Xóa .venv cũ..." -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $VenvDir
}
python -m venv --system-site-packages $VenvDir

# Dọn .venv cũ rời rạc bên trong web_compare nếu còn tồn tại
$OldVenv = Join-Path $Root "web_compare\.venv"
if (Test-Path $OldVenv) {
    Write-Host "  Dọn thư mục web_compare\.venv dư thừa..." -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $OldVenv
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

# 3. Cài đặt gói Python từ requirements.txt
Write-Host "`n[3/5] Cài đặt thư viện Python (FastAPI, Uvicorn, ReportLab, ...)..." -ForegroundColor Yellow
& $VenvPy -m pip install --upgrade pip --quiet
& $VenvPy -m pip install -r (Join-Path $Root "requirements.txt") --quiet
Write-Host "  Đã cài đặt xong requirements.txt vào .venv" -ForegroundColor Green

# 4. Cài đặt & Build lại cả 2 Frontend React (web_compare + web_pcb_app)
Write-Host "`n[4/5] Cài đặt phụ thuộc & Build 2 giao diện React/Vite..." -ForegroundColor Yellow
$frontends = @(
    @{ Name = "Web So sánh 3 mô hình AI (web_compare)"; Path = (Join-Path $Root "web_compare\frontend") },
    @{ Name = "Web Ứng dụng phân biệt lỗi PCB (web_pcb_app)"; Path = (Join-Path $Root "web_pcb_app\frontend") }
)

foreach ($fe in $frontends) {
    Write-Host "  -> $($fe.Name)" -ForegroundColor Cyan
    Push-Location $fe.Path
    try {
        if ($CleanFrontend -and (Test-Path "node_modules")) {
            Remove-Item -Recurse -Force "node_modules"
        }
        npm install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "npm install thất bại tại $($fe.Path)" }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build thất bại tại $($fe.Path)" }
    } finally {
        Pop-Location
    }
}

# 5. Chạy chẩn đoán tổng thể môi trường
Write-Host "`n[5/5] Kiểm tra tổng thể môi trường (check_env.py)..." -ForegroundColor Yellow
& $VenvPy (Join-Path $Root "check_env.py")
if ($LASTEXITCODE -ne 0) {
    throw "Kiểm tra môi trường phát hiện lỗi!"
}

Write-Host "`nHoàn tất! Chạy .\start_all.ps1 để bật đồng thời cả 2 ứng dụng web." -ForegroundColor Green
