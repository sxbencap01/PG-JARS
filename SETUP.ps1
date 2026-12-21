param([ValidateSet('cpu','cuda124')][string]$Device='cuda124')
$ErrorActionPreference='Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    py -3.12 -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required; install it and rerun SETUP.ps1.' }
}
if ($Device -eq 'cuda124') {
    & $pythonPath -m pip install --upgrade --force-reinstall --no-deps torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
} else {
    & $pythonPath -m pip install --upgrade --force-reinstall --no-deps torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $pythonPath -m pip install -e "${projectRoot}[inference,test]"
if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed.' }
& $pythonPath -B (Join-Path $projectRoot 'tools/audit_workspace.py') --environment-only
if ($LASTEXITCODE -ne 0) { throw 'Environment audit failed; inspect audit/WORKSPACE_READINESS.json.' }
