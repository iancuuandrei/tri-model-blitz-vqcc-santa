# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$Tools = 'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts'
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:QHDL_SCRIPTS=$Tools
$env:QHDL_WORK=Join-Path $PWD 'work/qhdl'
$env:QHDL_OUTPUTS=Join-Path $PWD 'work/qout'
$env:QHDL_INVSQRT_REF_CACHE=Join-Path $PWD 'work/qhdl_ref.npz'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
New-Item -ItemType Directory -Force -Path 'work','analysis' | Out-Null
$env:TEMP=Join-Path $PWD 'work'
$env:TMP=$env:TEMP
& $Python -B src/check_outcomes.py output
if ($LASTEXITCODE -ne 0) {throw 'QHDL alloutcome failure'}
& $Python -B src/branches.py output/invsqrt.kmx
if ($LASTEXITCODE -ne 0) {throw 'measurement check failure'}
& $Python -B src/witness.py
if ($LASTEXITCODE -ne 0) {throw 'rank witness failure'}
$binary=Join-Path $PWD 'output/invsqrt.kmb'
$hex=(Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
$fast=Get-Content -Raw 'output/vqk.json' | ConvertFrom-Json
$build=Get-Content -Raw 'output/build.json' | ConvertFrom-Json
if ($hex -ne $fast.circuit_sha256 -or $build.kmx_sha256 -ne (Get-FileHash -LiteralPath 'output/invsqrt.kmx').Hash) {throw 'digest mismatch'}
# The official serializer checks that the binary round-trips the text.
# Supply this exact text to QHDL when its Windows Python has no Kickmix wheel.
$workspace=Join-Path $env:QHDL_WORK ($hex.Substring(0,12))
New-Item -ItemType Directory -Force -Path $workspace | Out-Null
Copy-Item -LiteralPath 'output/invsqrt.kmx' -Destination (Join-Path $workspace 'circuit.kmx')
foreach ($rewrite in 'and3-dirty-mbu','phase-fold','single-toffoli-mbu','u3-mbu') {
    & $Python -B (Join-Path $Tools 'qhdl.py') census -c $binary --class $rewrite | Set-Content -Encoding utf8 -Path "analysis/qhdl_$rewrite.json"
    if ($LASTEXITCODE -ne 0) {throw "QHDL census failure for $rewrite"}
}
