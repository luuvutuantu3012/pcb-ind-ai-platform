$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  DEPLOY 2 TRANG WEB VINH VIEN 24/7 LEN HUGGING FACE SPACES (MIEN PHI)" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  1. Mo: https://huggingface.co/settings/tokens" -ForegroundColor Yellow
Write-Host "  2. Bam 'Create new token' -> chon quyen 'Write' -> copy ma hf_..." -ForegroundColor Yellow
Write-Host ""
& $VenvPy (Join-Path $Root "deploy_hf_spaces.py")