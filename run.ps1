# One-click run: creates the Python environment (first time only), installs the packages,
# runs every experiment, and opens the results page.
# Usage (from this folder):  powershell -ExecutionPolicy Bypass -File .\run.ps1

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating the Python environment (.venv) ..."
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.13 -m venv .venv } else { python -m venv .venv }
}

Write-Host "Installing packages ..."
& ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Package installation failed." }

Write-Host "Running the experiments (about 20-30 minutes) ..."
& ".venv\Scripts\python.exe" "src\run_all.py"
if ($LASTEXITCODE -ne 0) { throw "The run stopped with an error; see the message above." }

Write-Host "Done. Opening results\index.html ..."
Invoke-Item "results\index.html"
