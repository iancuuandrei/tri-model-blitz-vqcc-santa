# SPDX-License-Identifier: Apache-2.0
param([int]$Prior=0, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Jobs)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$work=Join-Path $root 'work'
$logs=Join-Path $root 'logs'
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
$env:TEMP=$work
$env:TMP=$work
$env:CUDA_CACHE_PATH=$work
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONPATH=$PSScriptRoot
Set-Location -LiteralPath $work
if ($Prior -gt 0) {Wait-Process -Id $Prior -ErrorAction SilentlyContinue}
foreach($job in $Jobs) {
    if($job -notmatch '^[a-z0-9]+$'){throw 'unexpected job'}
    $file=Join-Path $logs ($job+'.log')
    $err=Join-Path $logs ($job+'.err')
    Write-Output ("Start "+$job+" "+(Get-Date -Format o))
    & $python -B -u ../src/grid12.py $job 1> $file 2> $err
    if($LASTEXITCODE -ne 0){throw "job $job failed"}
    Write-Output ("Finish "+$job+" "+(Get-Date -Format o))
}
