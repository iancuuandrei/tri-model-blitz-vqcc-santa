# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Official,
 [Parameter(Mandatory)][string]$WslPython,
 [string]$Python='python.exe',
 [string]$CPUs='0,2',
 [switch]$SkipNative
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
if (!$SkipNative) {& "$PSScriptRoot\smoke.ps1" -Official $Official -Python $Python -Batches 16}
foreach($action in @('engine','official')) {
    & $Python -uB qualify.py --official $Official --wsl-python $WslPython --threads 2 --cpus $CPUs --action $action
    if($LASTEXITCODE) {throw "Verification failed at $action"}
}
& $Python -uB tally.py
if ($LASTEXITCODE) {throw 'Failed receipt reconciliation'}

