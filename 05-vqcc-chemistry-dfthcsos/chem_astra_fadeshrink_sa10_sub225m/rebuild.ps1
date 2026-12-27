# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$Verifier = (Join-Path $PSScriptRoot '..\..\data\official\verifiers\dfthcsos'),
    [string]$Compiler = 'g++.exe',
    [ValidateSet('all','seed','polish')][string]$Part = 'all'
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:DFTHCSOS=(Resolve-Path -LiteralPath $Verifier).Path
$env:TEMP=$PWD.Path
$env:TMP=$PWD.Path
$env:CUDA_CACHE_PATH=Join-Path $PWD.Path '.cuda'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
function Invoke-StagePython {
    & $Python -B -u @args
    if($LASTEXITCODE){throw "Stage failed with exit code $LASTEXITCODE"}
}
if($Part -in 'all','seed'){
    & $Compiler -O3 -std=c++17 -ffast-math -static -shared one.cc -o one.dll
    if($LASTEXITCODE){throw 'one.cc compilation failed'}
    Invoke-StagePython raw.py
    Invoke-StagePython density.py
    Invoke-StagePython fresh.py
}
if($Part -in 'all','polish'){
    Invoke-StagePython production.py
}
