# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE=$env:PYTHONUTF8=$env:CUDA_CACHE_DISABLE='1'
$env:PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128'
$env:CUDA_VISIBLE_DEVICES='0'
$env:TMP=$env:TEMP=$env:TMPDIR=$env:TORCH_HOME=$env:PYTHONPATH=$PSScriptRoot
$env:TORCHINDUCTOR_CACHE_DIR=$env:CUDA_CACHE_PATH=$env:TRITON_CACHE_DIR=$PSScriptRoot

$env:PYTHONFAULTHANDLER="1"
$env:LM_GRAPH="0"
