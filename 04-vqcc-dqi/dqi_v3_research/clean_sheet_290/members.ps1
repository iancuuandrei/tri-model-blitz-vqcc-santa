# SPDX-License-Identifier: Apache-2.0
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
if(-not (Test-Path -LiteralPath $env:TMP)){ $null=New-Item -ItemType Directory -Path $env:TMP }
foreach ($member in 'astra','fable','neon_phase','neon_moments','neon_geometry','neon_reversible'){
    python -I -B chair/replay_member.py $member
    if ($LASTEXITCODE -ne 0){throw "Check failed for $member"}
}
