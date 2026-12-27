# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Data,
 [Parameter(Mandatory)][string]$WslPython,
 [string]$Python='python.exe',
 [string]$CPUs='0,1'
)
$ErrorActionPreference='Stop'
$Data=(Resolve-Path -LiteralPath $Data).Path
Set-Location -LiteralPath $PSScriptRoot
& $Python -B qualify.py --official $Data --wsl-python $WslPython --threads 2 --cpus $CPUs --action engine
if($LASTEXITCODE){throw 'Native screening failed.'}
$info=Get-Content dqi.resources.json -Raw | ConvertFrom-Json
$report=Get-Content ("receipts/"+$info.sha256.Substring(0,16)+"/engine.json") -Raw | ConvertFrom-Json
if($report.verified_shots -ne 512000 -or $report.value_errors -or $report.phase_errors -or $report.mean_score -ge 308412467306){throw 'Circuit did not qualify for official verification.'}