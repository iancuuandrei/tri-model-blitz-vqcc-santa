# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:PYTHONPATH=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:TORCH_HOME=$PSScriptRoot
$env:CUDA_CACHE_PATH=Join-Path $PSScriptRoot '.cudacache'
$env:TORCHINDUCTOR_CACHE_DIR=Join-Path $PSScriptRoot '.inductor'
$env:TRITON_CACHE_DIR=Join-Path $PSScriptRoot '.triton'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:V7_FAST='0'
$env:CUDA_VISIBLE_DEVICES='-1'
function Invoke-Astra90Cpu {
    $env:CUDA_VISIBLE_DEVICES='-1'
    & $py -B -u @args
    if($LASTEXITCODE -ne 0){throw "CPU worker failed ($LASTEXITCODE)"}
}
function Invoke-Astra90Gpu {
    $env:CUDA_VISIBLE_DEVICES='0'
    try {
        & $py -B -u serial.py @args
        if($LASTEXITCODE -ne 0){throw "CUDA worker failed ($LASTEXITCODE)"}
    } finally {
        $env:CUDA_VISIBLE_DEVICES='-1'
    }
}

