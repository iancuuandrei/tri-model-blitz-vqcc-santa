# SPDX-License-Identifier: Apache-2.0
param(
 [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
 [string]$Project='D:\tri-model-blitz\04-google-quantum-vqcc',
 [ValidateSet(9,10,11,12)][int]$Bits=10,
 [switch]$TrainOnly,
 [switch]$FinalizeOnly,
 [switch]$ReplayOnly
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:DFTHCSOS=Join-Path $Project 'data\official\verifiers\dfthcsos'
$env:TEMP=$PWD.Path
$env:TMP=$PWD.Path
$env:CUDA_CACHE_PATH=Join-Path $PWD.Path '.cuda'
$env:PYTHONDONTWRITEBYTECODE='1'
function Invoke-VerifiedPython {
    & $Python -B -u @args
    if($LASTEXITCODE -ne 0){throw "Python failed $args"}
}
if(!$FinalizeOnly){
    Invoke-VerifiedPython raw.py --compact
    Invoke-VerifiedPython positive_train.py --deterministic
}
if($TrainOnly){return}
& g++.exe -O3 -std=c++17 -ffast-math -static -shared one.cc -o one.dll
if($LASTEXITCODE -ne 0){throw 'Building one.cc failed'}
$name="raw_b$Bits"
Invoke-VerifiedPython joint.py cone_127_48.npz raw "b$Bits"
$report=Get-Content "$name.json" -Raw | ConvertFrom-Json
if(!$report.pass_numeric){throw "The $Bits-bit candidate failed the numerical gates"}
$env:PROJECT=$Project
$env:WSLENV="PROJECT/p:"+$env:WSLENV
& wsl.exe -d Ubuntu --cd $PSScriptRoot -- bash compile.sh $name
if($LASTEXITCODE -ne 0){throw 'Circuit compilation or proof failed'}
if(!$ReplayOnly){
    & wsl.exe -d Ubuntu --cd $PSScriptRoot -- bash admit.sh $name verify
    if($LASTEXITCODE -ne 0){throw 'Official verification failed'}
}
Get-ChildItem -LiteralPath $name -File | Sort-Object Name | Get-FileHash -Algorithm SHA256 | Format-Table Hash,Path
