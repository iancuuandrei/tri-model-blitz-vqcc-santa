# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
if (!(Test-Path -LiteralPath .\receipts\combined\verifier-run-0-1-2.json)) {throw 'Expected three completed Google draws'}
python -B summarize.py
if ($LASTEXITCODE) {throw 'receipt mismatch'}
python -Bu rank_cache.py stack --emit > stack/q900_build.log
if ($LASTEXITCODE) {throw 'cache plan'}
python -Bu account.py compile stack/local/first.kmb receipts/combined_counts > stack/profile.log
if ($LASTEXITCODE) {throw 'guard analysis'}
wsl.exe -e bash scope.sh bash -ec 'python -uB account.py audit stack/local/first.kmb receipts/combined_counts receipts/combined/official-0.json > stack/profile_run.log 2>&1 || { tail -12 stack/profile_run.log; exit 1; }'
if ($LASTEXITCODE) {throw 'charge attribution'}
python -B summarize.py
if ($LASTEXITCODE) {throw 'final accounting'}
wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py sweep stack/ablation/q900.kmb receipts/combined900 --threads 3 > stack/q900_screen.log 2>&1 || { tail -12 stack/q900_screen.log; exit 1; }'
if ($LASTEXITCODE) {throw 'Q900 sweep'}
Get-Content .\receipts\combined900\sweep.json

