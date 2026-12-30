# SPDX-License-Identifier: Apache-2.0
Set-Location -LiteralPath $PSScriptRoot
$py='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE=$env:PYTHONUTF8=$env:CUDA_CACHE_DISABLE='1'
$env:TITAN_TF32=$env:NVIDIA_TF32_OVERRIDE=$env:LM_GRAPH='0'
$env:CUDA_VISIBLE_DEVICES='0'
$env:TMP=$env:TEMP=$env:TMPDIR=$env:TORCH_HOME=$env:TORCHINDUCTOR_CACHE_DIR=$env:CUDA_CACHE_PATH=$env:TRITON_CACHE_DIR="$PSScriptRoot\_tmp"
$env:PYTHONPATH="$PSScriptRoot;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
