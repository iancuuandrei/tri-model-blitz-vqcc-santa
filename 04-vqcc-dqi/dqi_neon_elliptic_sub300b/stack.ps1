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
if (Test-Path -LiteralPath .\stack) {throw 'Use a fresh extraction'}
python -B prepare.py stack --early
if ($LASTEXITCODE) {throw 'stack preparation failed'}
python -B init_stack.py stack
if ($LASTEXITCODE) {throw 'stage linking failed'}
python -B stack_config.py
if ($LASTEXITCODE) {throw 'compiler hook setup failed'}
wsl.exe -e bash scope.sh bash -ec 'python -uB test_phase6.py > phase6.log && python -uB stack/run.py > stack/emission.log 2>&1'
if ($LASTEXITCODE) {throw 'See phase6.log and stack/emission.log'}
python -Bu local_lower.py stack > stack/lower.log
if ($LASTEXITCODE) {throw 'stack lowering failed'}
wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py sweep stack/local/first.kmb receipts/combined --threads 3 > combined.log'
if ($LASTEXITCODE) {throw 'combined prescreen failed'}
Get-Content .\receipts\combined\sweep.json

