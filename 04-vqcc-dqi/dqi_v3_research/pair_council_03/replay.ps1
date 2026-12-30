# SPDX-License-Identifier: Apache-2.0
# PowerShell 7.5+, Python with NumPy and psutil, MinGW g++. Local CPU references only.
param([switch]$Quick)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
foreach($folder in 'tmp','receipts'){
    if(-not (Test-Path -LiteralPath $folder)){ $null=New-Item -ItemType Directory -Path $folder }
}
function Test-PairCouncilInputs {
    $old=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_02'
    $lines=Get-Content -LiteralPath (Join-Path $old 'RESEARCH.sha256')
    foreach($line in $lines){
        $h,$rel=$line -split '  ',2
        if($rel -match '\.\.|\.kmb|^[\\/]|:'){throw "Unexpected archive member"}
        $path=Join-Path $old $rel
        if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $h){throw "Archived input changed $rel"}
    }
    Write-Output "VERIFIED prior files $($lines.Count)"
}
function Invoke-JointPairResearch([string]$Name,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$Name.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Research test failed $Name"}
}
Test-PairCouncilInputs
foreach($name in 'dual','interval','quad_interval','complement','locator'){
    g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o "tmp/$name.dll" "chair/$name.cpp"
    if($LASTEXITCODE -ne 0){throw "Local value reference failed $name"}
}
foreach($name in 'information','degree','spectrum','occupancy','quad_rank'){Invoke-JointPairResearch $name}
if($Quick){
    Invoke-JointPairResearch 'bridge' @('--fast')
    Invoke-JointPairResearch 'interval' @('--fast')
    Invoke-JointPairResearch 'quad' @('--fast')
    Invoke-JointPairResearch 'interval' @('--fast','--quad')
    Invoke-JointPairResearch 'complement' @('--fast')
    Invoke-JointPairResearch 'locator' @('--fast')
}else{
    foreach($name in 'dual','bridge','interval','stress','quad'){Invoke-JointPairResearch $name}
    Invoke-JointPairResearch 'interval' @('--quad')
    Invoke-JointPairResearch 'complement'
    Invoke-JointPairResearch 'locator'
    Invoke-JointPairResearch 'consolidate'
}
Test-PairCouncilInputs
