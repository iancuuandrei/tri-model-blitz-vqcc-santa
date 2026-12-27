# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
python -Bu account.py compile stack/ablation/q900.kmb receipts/width_counts > stack/profile900.log
if ($LASTEXITCODE) {throw 'width guard analysis'}
wsl.exe -e bash scope.sh bash -ec 'python -uB account.py audit stack/ablation/q900.kmb receipts/width_counts receipts/combined900/official-0.json > stack/profile900_run.log 2>&1 || { tail -12 stack/profile900_run.log; exit 1; }'
if ($LASTEXITCODE) {throw 'width charge attribution'}
python -B report.py
if ($LASTEXITCODE) {throw 'width comparison'}

