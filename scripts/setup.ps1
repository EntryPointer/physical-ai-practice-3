# Setup for Physical AI Practice 3 (Windows / PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }

Write-Host "Practice 3 root: $Root"
Write-Host "Скопируйте scripts/*.py в рабочую копию ap-physiclaai-3 и примените local.patch:"
Write-Host "  git apply scripts/local.patch"
Write-Host ""
Write-Host "Чекпоинты для проверки:"
Write-Host "  results/bc_1k.pt"
Write-Host "  results/bc_10k.pt"
Write-Host ""
Write-Host "Пример inference:"
Write-Host "  python3 inference.py --checkpoint results/bc_1k.pt --model bc --episodes 50 --seed 999"
Write-Host "  python3 inference.py --checkpoint results/bc_10k.pt --model bc --episodes 50 --seed 999"
