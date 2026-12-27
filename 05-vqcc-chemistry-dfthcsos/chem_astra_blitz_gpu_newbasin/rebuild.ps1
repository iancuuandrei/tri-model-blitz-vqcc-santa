# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$Verifier = (Join-Path $PSScriptRoot '..\..\data\official\verifiers\dfthcsos'),
    [string]$Compiler = 'g++.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:DFTHCSOS = (Resolve-Path -LiteralPath $Verifier).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:CUDA_CACHE_PATH = Join-Path $PWD.Path '.cuda'
$env:TMP = $PWD.Path
$env:TEMP = $PWD.Path
& $Compiler -O3 -std=c++17 -ffast-math -static -shared one.cc -o one.dll
if ($LASTEXITCODE -ne 0) { throw 'Native coordinate solver did not compile.' }
& $Python -u generate.py
if ($LASTEXITCODE -ne 0) { throw 'Factor generation failed.' }
Write-Output 'The generated NPZ is in best. Run bash admit.sh best in WSL for synthesis, proof and three serial official calls.'
