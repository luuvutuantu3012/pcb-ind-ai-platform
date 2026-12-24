$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "[LỖI] Không tìm thấy .venv. Hãy chạy .\setup_env.ps1 trước!" -ForegroundColor Red
    exit 1
}

$ToolsDir = Join-Path $Root "tools"
$Cloudflared = Join-Path $ToolsDir "cloudflared.exe"
if (-not (Test-Path $Cloudflared)) {
    New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
    Write-Host "[1/4] Đang tải Cloudflare Tunnel (cloudflared.exe)..." -ForegroundColor Cyan
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $Cloudflared
}

$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogCompare = Join-Path $LogDir "tunnel_compare.log"
$LogAoi = Join-Path $LogDir "tunnel_aoi.log"
Remove-Item -Force -ErrorAction SilentlyContinue $LogCompare, $LogAoi

Write-Host "[2/4] Đang khởi tạo 2 đường hầm HTTPS công khai (Cloudflare Tunnel)..." -ForegroundColor Cyan
$pTunCompare = Start-Process -FilePath $Cloudflared -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000", "--logfile", $LogCompare) -PassThru -WindowStyle Hidden
$pTunAoi = Start-Process -FilePath $Cloudflared -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8001", "--logfile", $LogAoi) -PassThru -WindowStyle Hidden

function Wait-TunnelUrl([string]$LogPath, [int]$TimeoutSec = 25) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $LogPath) {
            $txt = Get-Content -Path $LogPath -Raw -ErrorAction SilentlyContinue
            if ($txt -match "https://[a-z0-9-]+\.trycloudflare\.com") {
                return $Matches[0]
            }
        }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

$CompareUrl = Wait-TunnelUrl -LogPath $LogCompare
$AoiUrl = Wait-TunnelUrl -LogPath $LogAoi

if (-not $CompareUrl -or -not $AoiUrl) {
    Write-Host "[LỖI] Không lấy được link trycloudflare.com. Kiểm tra kết nối mạng và log tại results\logs\." -ForegroundColor Red
    Stop-Process -Id $pTunCompare.Id, $pTunAoi.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

Write-Host "[3/4] Đang khởi động 2 backend AI (RTX GPU) kết nối chéo 2 link công khai..." -ForegroundColor Cyan
# Dừng tiến trình cũ đang chiếm cổng 8000/8001 nếu có
foreach ($port in @(8000, 8001)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}
Start-Sleep -Milliseconds 600

$env:PCB_APP_URL = $AoiUrl
$env:COMPARE_APP_URL = $CompareUrl
$pWebCompare = Start-Process -FilePath $VenvPy -ArgumentList @("-m", "uvicorn", "web_compare.backend.main:app", "--host", "127.0.0.1", "--port", "8000") -WorkingDirectory $Root -PassThru -WindowStyle Minimized
$pWebAoi = Start-Process -FilePath $VenvPy -ArgumentList @("-m", "uvicorn", "web_pcb_app.backend.main:app", "--host", "127.0.0.1", "--port", "8001") -WorkingDirectory $Root -PassThru -WindowStyle Minimized

Start-Sleep -Seconds 3
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  2 TRANG WEB PCB-IND AI ĐÃ CÔNG KHAI CHO NHIỀU NGƯỜI TRUY CẬP!" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  1. Web So sánh 4 Mô hình AI : $CompareUrl" -ForegroundColor Cyan
Write-Host "  2. Ứng dụng PCB AOI         : $AoiUrl" -ForegroundColor Yellow
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Nhấn phím bất kỳ để TẮT 2 đường hầm (hoặc đóng cửa sổ này để dừng)." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
Stop-Process -Id $pTunCompare.Id, $pTunAoi.Id, $pWebCompare.Id, $pWebAoi.Id -Force -ErrorAction SilentlyContinue
Write-Host "Đã dừng các đường hầm và server." -ForegroundColor Yellow