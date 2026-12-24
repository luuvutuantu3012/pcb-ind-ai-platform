<#
.SYNOPSIS
    Khởi chạy đồng thời cả 2 ứng dụng web:
      - Cổng 8000: Web So sánh 3 mô hình AI (YOLO26n vs YOLOv8n vs D-FINE-n)
      - Cổng 8001: Web Ứng dụng phân biệt lỗi PCB (PCB AOI Inspector)
#>
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Chưa tìm thấy .venv gốc. Đang tự động chạy setup_env.ps1..." -ForegroundColor Yellow
    & (Join-Path $Root "setup_env.ps1")
}

# Dừng tiến trình cũ đang chiếm cổng 8000 hoặc 8001 (nếu có)
& (Join-Path $Root "stop_all.ps1")

$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$CompareOut = Join-Path $LogDir "web_compare_8000.log"
$CompareErr = Join-Path $LogDir "web_compare_8000.err.log"
$PcbOut     = Join-Path $LogDir "web_pcb_app_8001.log"
$PcbErr     = Join-Path $LogDir "web_pcb_app_8001.err.log"

Write-Host "Đang khởi động Web So sánh 3 mô hình AI (cổng 8000)..." -ForegroundColor Cyan
$p1 = Start-Process -FilePath $Python `
    -ArgumentList "-m", "uvicorn", "web_compare.backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $CompareOut `
    -RedirectStandardError $CompareErr `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Đang khởi động Ứng dụng phân biệt lỗi PCB (cổng 8001)..." -ForegroundColor Cyan
$p2 = Start-Process -FilePath $Python `
    -ArgumentList "-m", "uvicorn", "web_pcb_app.backend.main:app", "--host", "127.0.0.1", "--port", "8001" `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $PcbOut `
    -RedirectStandardError $PcbErr `
    -WindowStyle Hidden `
    -PassThru

# Chờ cả 2 server phản hồi /api/health
$ready8000 = $false
$ready8001 = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    if (-not $ready8000) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ready8000 = $true }
        } catch {}
    }
    if (-not $ready8001) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:8001/api/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ready8001 = $true }
        } catch {}
    }
    if ($ready8000 -and $ready8001) { break }
}

Write-Host ""
Write-Host "=============================================================" -ForegroundColor Green
Write-Host "  HỆ THỐNG WEB PCB-IND v4 ĐÃ SẴN SÀNG" -ForegroundColor Green
Write-Host "=============================================================" -ForegroundColor Green
Write-Host ("  [8000] So sánh 3 mô hình AI  : http://127.0.0.1:8000  (PID={0}, Ready={1})" -f $p1.Id, $ready8000) -ForegroundColor Cyan
Write-Host ("  [8001] Phân biệt lỗi PCB AOI : http://127.0.0.1:8001  (PID={0}, Ready={1})" -f $p2.Id, $ready8001) -ForegroundColor Yellow
Write-Host "  Logs : results\logs\" -ForegroundColor DarkGray
Write-Host "  Dừng : .\stop_all.ps1" -ForegroundColor DarkGray
Write-Host "=============================================================" -ForegroundColor Green
