param([string]$Python = "D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=""
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
g++ -std=c++20 -O3 -march=native -shared -static-libgcc -static-libstdc++ sweep.cpp -o sweep.dll
if ($LASTEXITCODE -ne 0) {throw "Numeric helper build failed"}
& $Python -B -u rebuild70.py
if ($LASTEXITCODE -ne 0) {throw "Byte comparison failed"}

