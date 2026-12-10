# Sets up an isolated Python 3.12 environment with uv and runs every revision experiment.
# Usage (PowerShell, in this folder):  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# The machine stays usable: the job runner uses (logical CPUs - 2) single-threaded workers.
param([string]$RunArgs = "")
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path results_rerun | Out-Null
Start-Transcript -Path (Join-Path $PSScriptRoot "results_rerun\setup.log") -Force | Out-Null

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv (user folder)..."
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

# The environment lives outside OneDrive so that it is not synchronised.
$venv = Join-Path $env:LOCALAPPDATA "romit-venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) {
    uv venv --python 3.12 $venv
}
$py = Join-Path $venv "Scripts\python.exe"
function Check($what) { if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $what"; Stop-Transcript | Out-Null; exit 1 } }
uv pip install --python $py -r requirements-experiments.txt; Check "requirements"
uv pip install --python $py --no-deps powershap==0.1.0.1; Check "powershap"
# knockpy has C extensions; without a C++ compiler on Windows it cannot be built, and the
# knockoff selectors are then skipped here (they are run on another machine).
uv pip install --python $py --no-deps knockpy==1.3.5
if ($LASTEXITCODE -ne 0) { Write-Host "knockpy not available: skipping the knockoff selectors"; $env:ROMIT_SKIP_KNOCKOFF = "1" }
uv pip install --python $py --no-deps -e .; Check "romit"
& $py -c "import numpy, pandas, sklearn, lightgbm, arfs, powershap, boruta, romit; print('imports ok')"; Check "imports"

& $py -m pytest -q tests; Check "tests"
& $py experiments\prepare_data.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Real datasets missing (README, section Datasets): running the synthetic experiments only."
    if ($RunArgs -notmatch "--only") { $RunArgs = "--only synthetic $RunArgs" }
}

# Lower priority so that interactive work is not slowed down.
New-Item -ItemType Directory -Force -Path results_rerun | Out-Null
$p = Start-Process -FilePath $py -ArgumentList "experiments\run_all.py $RunArgs" -WorkingDirectory $PSScriptRoot `
     -RedirectStandardOutput "results_rerun\run_all.log" -RedirectStandardError "results_rerun\run_all.err" `
     -WindowStyle Hidden -PassThru
$p.PriorityClass = "BelowNormal"
Write-Host "Experiments started (PID $($p.Id)). Progress: results_rerun\run_all.log"
Stop-Transcript | Out-Null
