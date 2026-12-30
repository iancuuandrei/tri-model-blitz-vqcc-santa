# SPDX-License-Identifier: Apache-2.0
# CPU-only reference tests. Uses PowerShell 7.5+, Python with psutil and NumPy, MinGW g++.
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
function Test-PreviousPairRound {
    $old=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_03'
    $lines=Get-Content -LiteralPath (Join-Path $old 'RESEARCH.sha256')
    foreach($line in $lines){
        $h,$rel=$line -split '  ',2
        if($rel -match '\.\.|\.kmb|^[\\/]|:'){throw "Unexpected archive member"}
        $path=Join-Path $old $rel
        if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $h){throw "Archived input changed $rel"}
    }
    Write-Output "VERIFIED prior files $($lines.Count)"
}
function Invoke-FactorResearch([string]$Name,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$Name.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Research test failed $Name"}
}
Test-PreviousPairRound
foreach($name in 'locator','selector','ordered'){
    $src=if($name -eq 'locator'){'../pair_council_03/chair/locator.cpp'}else{"chair/$name.cpp"}
    g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o "tmp/$name.dll" $src
    if($LASTEXITCODE -ne 0){throw "CPU value reference failed $name"}
}
foreach($name in 'degree11','planes64','raise_degree','trees4','transpose','update4'){Invoke-FactorResearch $name}
if($Quick){
    Invoke-FactorResearch 'three_factor' @('--fast')
    Invoke-FactorResearch 'chain4' @('--wide','--fast')
    Invoke-FactorResearch 'q2chain' @('--fast')
}else{
    Invoke-FactorResearch 'three_factor'
    Invoke-FactorResearch 'chain4'
    Invoke-FactorResearch 'chain4' @('--transposed')
    Invoke-FactorResearch 'chain4' @('--selector')
    Invoke-FactorResearch 'chain4' @('--remainder')
    Invoke-FactorResearch 'chain4' @('--wide')
    Invoke-FactorResearch 'q2chain'
    Invoke-FactorResearch 'consolidate'
}
Test-PreviousPairRound
