# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
if (!(Test-Path -LiteralPath .\fusion\wires.json)) {throw 'Expected completed source emission'}
python -Bu local_lower.py > lower.log
if ($LASTEXITCODE) {throw 'lowering failed'}
python -Bu specialize.py final 889 > specialize.log
if ($LASTEXITCODE) {throw 'specialization failed'}
wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py sweep fusion/width_final/q889.kmb receipts/mode --threads 3 > mode.log'
if ($LASTEXITCODE) {throw 'prescreen failed'}
Get-Content .\receipts\mode\sweep.json

