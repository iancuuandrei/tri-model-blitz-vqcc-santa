# SPDX-License-Identifier: Apache-2.0
param([int]$OwnPid)
. "$PSScriptRoot\env94.ps1"
$env:CUDA_VISIBLE_DEVICES=''
if ($OwnPid) {
    $recorded=[int](Get-Content -LiteralPath 'run35.pid')
    if ($recorded -ne $OwnPid){throw 'Only the recorded previous worker may be awaited'}
    $worker=Get-Process -Id $OwnPid -ErrorAction SilentlyContinue
    if ($worker){$worker.WaitForExit()}
}
$used=nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0
if ([int]$used -ne 0){throw 'Device occupied'}
if (-not (Test-Path '.\greedy144.dll')){
    & g++ -std=c++17 -O3 -march=native -ffp-contract=off -mstackrealign -shared -static -o greedy144.dll greedy144.cpp
    if($LASTEXITCODE -ne 0){throw 'Native rank updates'}
}
if (Test-Path -LiteralPath '.\stop144'){
    if ((Get-Content -LiteralPath '.\stop144') -ne 'restart with CUDA 4096-state DP after H4full'){throw 'Pause requested'}
    Remove-Item -LiteralPath '.\stop144'
}
& $py -u -B batch144.py
if ($LASTEXITCODE -ne 0){throw 'Search queue paused'}

