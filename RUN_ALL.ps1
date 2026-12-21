param([string]$RunId='paper1_v141_clean',[switch]$AllowCpu)
$ErrorActionPreference='Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Run SETUP.ps1 first.' }
$env:PYTHONDONTWRITEBYTECODE='1'
& $pythonPath -B (Join-Path $PSScriptRoot 'run_paper1.py') doctor
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed; inspect audit/DOCTOR.json.' }
if (-not $AllowCpu) {
    & $pythonPath -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 2)"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA is unavailable. Run SETUP.ps1 -Device cuda124, or explicitly use RUN_ALL.ps1 -AllowCpu for a slow CPU run.' }
}
& $pythonPath -B (Join-Path $PSScriptRoot 'run_paper1.py') all --run-id $RunId
if ($LASTEXITCODE -ne 0) { throw 'Run stopped; existing artifacts are retained. Fix the cause before resuming.' }
