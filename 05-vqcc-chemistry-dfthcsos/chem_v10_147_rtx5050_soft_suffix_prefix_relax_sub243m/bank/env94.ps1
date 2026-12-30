# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:CUDA_CACHE_DISABLE='1'
$env:PYTHONPATH=$PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:TORCH_HOME=$PSScriptRoot
$env:CUDA_CACHE_PATH=Join-Path $PSScriptRoot '.cudacache'
$env:TORCHINDUCTOR_CACHE_DIR=Join-Path $PSScriptRoot '.inductor'
$env:TRITON_CACHE_DIR=Join-Path $PSScriptRoot '.triton'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:V7_FAST="1"
