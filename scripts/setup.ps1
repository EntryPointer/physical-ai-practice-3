# Setup for Physical AI Practice 3 (Windows / PowerShell)
# Поднимает Docker-контейнер курса и раскладывает артефакты преподавателя.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }

Write-Host "Practice 3 root: $Root"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker не найден. Установите Docker Desktop и повторите."
}

# Если рядом лежит стартовый репозиторий практики — запускаем контейнер.
$RunContainer = Join-Path $Root "scripts\run_container.sh"
if (Test-Path $RunContainer) {
    Write-Host "Запуск контейнера через WSL/Git Bash: ./scripts/run_container.sh"
    Write-Host "Внутри контейнера: pytest tests/; python3 train_bc.py ...; python3 inference.py ..."
} else {
    Write-Host "Стартовый репозиторий курса рядом не найден."
    Write-Host "Скопируйте scripts/*.py в рабочую копию ap-physiclaai-3 и примените local.patch:"
    Write-Host "  git apply scripts/local.patch"
}

# Чекпоинты из сдачи
$Results = Join-Path $Root "results"
Write-Host "Чекпоинты для проверки:"
Write-Host "  $($Results)\bc_1k.pt"
Write-Host "  $($Results)\bc_10k.pt"
Write-Host ""
Write-Host "Пример inference (из корня курса, после копирования весов):"
Write-Host "  python3 inference.py --checkpoint results/bc_1k.pt --model bc --episodes 50 --seed 999"
Write-Host "  python3 inference.py --checkpoint results/bc_10k.pt --model bc --episodes 50 --seed 999"
