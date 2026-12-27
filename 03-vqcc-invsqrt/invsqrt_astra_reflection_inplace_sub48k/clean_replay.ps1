# SPDX-License-Identifier: Apache-2.0
# Renders every delivered binary from just the source manifest.
param([string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
function Assert-ReplaySuccess {if($LASTEXITCODE -ne 0){throw "Native replay failed $LASTEXITCODE"}}
foreach($unit in @('proof','sweep','mapping')){
  & g++.exe -std=c++20 -O2 -fno-ipa-cp -fno-ipa-sra "$unit.cpp" -o "$unit.exe"
  Assert-ReplaySuccess
}
& .\mapping.exe
Assert-ReplaySuccess
foreach($part in @('research','tune')){
  & $Python -u -B "$part.py"
  Assert-ReplaySuccess
}
& $Python -B rebuild.py --all
Assert-ReplaySuccess
foreach($part in @('lowtof','frontier','forensics')){
  & $Python -u -B "$part.py"
  Assert-ReplaySuccess
}
& .\proof.exe invsqrt.kmx invsqrt.tsv selected.raw | Tee-Object -FilePath proof.json
Assert-ReplaySuccess
& $Python -B replay_receipt.py
Assert-ReplaySuccess
