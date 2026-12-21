param(
    [switch]$Pilot,
    [string]$RunId=''
)
$ErrorActionPreference='Stop'
$trainingPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$trainingScript = Join-Path $PSScriptRoot 'tools/train_bank.py'
$trainingConfig = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'configs/train_bank.json') -Raw | ConvertFrom-Json
if (-not $trainingConfig.training_authorized) { throw 'Training is disabled in V14.1. Explicitly authorize a new execution before launching.' }
if ($Pilot) {
    if (-not $RunId) { $RunId = $trainingConfig.pilot_run_id }
    & $trainingPython -B $trainingScript prepare-pilot
} else {
    if (-not $RunId) { $RunId = $trainingConfig.run_id }
    & $trainingPython -B $trainingScript prepare
}
if ($LASTEXITCODE -ne 0) { throw 'Training preparation failed.' }
$trainingRun = Join-Path $PSScriptRoot ('training_runs/' + $RunId)
if (-not (Test-Path -LiteralPath (Join-Path $trainingRun 'EXECUTION.json'))) { throw 'Unknown frozen execution.' }
$trainingStdout = Join-Path $trainingRun 'supervisor.stdout.log'
$trainingStderr = Join-Path $trainingRun 'supervisor.stderr.log'
$trainingArguments = @('-u','-B',('"' + $trainingScript + '"'),'queue','--run',('"' + $trainingRun + '"'))
$trainingProcess = Start-Process -FilePath $trainingPython -ArgumentList $trainingArguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $trainingStdout -RedirectStandardError $trainingStderr -PassThru
Write-Output ('Started hidden training supervisor PID ' + $trainingProcess.Id + ' for ' + $RunId)
