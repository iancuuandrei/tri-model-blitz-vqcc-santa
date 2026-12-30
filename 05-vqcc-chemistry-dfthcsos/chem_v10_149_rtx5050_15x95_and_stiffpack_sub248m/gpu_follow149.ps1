# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE=$env:PYTHONUTF8='1'
$env:TMP=$env:TEMP=$env:TMPDIR=$PSScriptRoot
$env:PYTHONPATH="$PSScriptRoot\forge;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
if(!(Test-Path forge\runs\lock149.done)){throw 'lock incomplete'}
& python -B -u forge\recover149.py
if($LASTEXITCODE){throw 'one body failed'}
$env:CUDA_VISIBLE_DEVICES=''
$env:CPU_SEARCH144=$env:SEARCH144=$env:V7_FAST='1'
$env:PYTHONPATH=$PSScriptRoot
$env:BASE149='exports/gpu15.npz'
& python -B -u raw149.py 'gpu15=exports/gpu15.npz'
if($LASTEXITCODE){throw 'raw check failed'}
& python -B -u arms149.py 15_95_29 H0-gpu H5-gpu H1-gpu H4full-gpu H4eight-gpu
if($LASTEXITCODE){throw 'GPU base screening failed'}
