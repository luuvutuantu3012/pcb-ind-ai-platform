<#
.SYNOPSIS
    Dừng sạch các tiến trình web đang chạy trên cổng 8000 và 8001.
#>
$ports = @(8000, 8001)
$stopped = @()

foreach ($port in $ports) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        $procId = $c.OwningProcess
        if ($procId -and $procId -gt 0 -and ($stopped -notcontains $procId)) {
            try {
                Stop-Process -Id $procId -Force -ErrorAction Stop
                $stopped += $procId
                Write-Host "Đã dừng tiến trình PID=$procId trên cổng $port" -ForegroundColor Yellow
            } catch {}
        }
    }
}

if ($stopped.Count -eq 0) {
    Write-Host "Không có server nào đang chạy trên cổng 8000 / 8001." -ForegroundColor DarkGray
}
