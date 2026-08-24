<#
.SYNOPSIS
    One-shot development setup for BtcDcaSwingSupportTP on Windows.

.DESCRIPTION
    Creates .venv, installs Freqtrade + dev tooling, and seeds
    user_data/config.json and .env from the committed examples.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#>
[CmdletBinding()]
param(
    [string]$Python = "python",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Project root: $root" -ForegroundColor Cyan

# ----------------------------------------------------------------------
# Python version check - Freqtrade needs 3.11+
# ----------------------------------------------------------------------
$versionRaw = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
Write-Host "Python $versionRaw detected."

$parts = $versionRaw.Split('.')
$major = [int]$parts[0]
$minor = [int]$parts[1]
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 11)) {
    throw "Freqtrade requires Python 3.11 or newer (found $versionRaw)."
}

# ----------------------------------------------------------------------
# Virtualenv
# ----------------------------------------------------------------------
if ((Test-Path ".venv") -and $Force) {
    Write-Host "Removing the existing .venv ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".venv"
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..." -ForegroundColor Cyan
    & $Python -m venv .venv
} else {
    Write-Host ".venv already exists (use -Force to recreate)."
}

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtualenv interpreter not found at $venvPython"
}

# ----------------------------------------------------------------------
# Dependencies
# ----------------------------------------------------------------------
Write-Host "Installing dependencies (this pulls in TA-Lib, it can take a while) ..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip wheel
& $venvPython -m pip install -r requirements.txt -r requirements-dev.txt

# ----------------------------------------------------------------------
# Local config + secrets
# ----------------------------------------------------------------------
if (-not (Test-Path "user_data\config.json")) {
    Copy-Item "user_data\config.example.json" "user_data\config.json"
    Write-Host "Created user_data\config.json" -ForegroundColor Green
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env" -ForegroundColor Green
}

# ----------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------
Write-Host ""
Write-Host "Verifying the strategy loads ..." -ForegroundColor Cyan
& $venvPython -m freqtrade list-strategies --userdir user_data

Write-Host ""
Write-Host "Running the unit tests ..." -ForegroundColor Cyan
& $venvPython -m pytest

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host ""
Write-Host "  Activate the venv :  .\.venv\Scripts\Activate.ps1"
Write-Host "  Download data     :  freqtrade download-data --userdir user_data --config user_data/config.json -t 1h 1d 1w --timerange 20180101-"
Write-Host "  Backtest          :  freqtrade backtesting --userdir user_data --config user_data/config.json --strategy BtcDcaSwingSupportTP --timerange 20200101-"
Write-Host ""
Write-Host "In PyCharm: File > Open > this folder, then set the interpreter to .venv\Scripts\python.exe"
