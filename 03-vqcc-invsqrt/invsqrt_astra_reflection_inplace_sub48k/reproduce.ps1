# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch]$Refit,
    [switch]$Official,
    [switch]$NativeOnly
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
function Assert-ReflectionSuccess { if ($LASTEXITCODE -ne 0) {throw "Program exited with $LASTEXITCODE"} }
function Assert-EqualReflectionFile([string]$Left,[string]$Right) {
    if((Get-FileHash -LiteralPath $Left).Hash -ne (Get-FileHash -LiteralPath $Right).Hash){throw "Mismatch $Left $Right"}
}
foreach($unit in @('proof','sweep','intervals','mapping','cuts')){
    & g++.exe -std=c++20 -O2 -fno-ipa-cp -fno-ipa-sra "$unit.cpp" -o "$unit.exe"
    Assert-ReflectionSuccess
}
& .\mapping.exe
Assert-ReflectionSuccess
& .\cuts.exe
Assert-ReflectionSuccess
& .\intervals.exe
Assert-ReflectionSuccess
& $Python -B centers_exact.py
Assert-ReflectionSuccess
& $Python -B bounds.py
Assert-ReflectionSuccess
if($Refit){
    & .\sweep.exe > sweep.csv
    Assert-ReflectionSuccess
    foreach($part in @('synth','synth2','tree')){
        & $Python -B "$part.py"
        Assert-ReflectionSuccess
    }
    & $Python -B research.py --all --refit
    Assert-ReflectionSuccess
} else {
    & $Python -B research.py
    Assert-ReflectionSuccess
}
& $Python -B tune.py
Assert-ReflectionSuccess
& $Python -B rebuild.py --all
Assert-ReflectionSuccess
& $Python -B forensics.py
Assert-ReflectionSuccess
& $Python -B lowtof.py
Assert-ReflectionSuccess
& $Python -B frontier.py
Assert-ReflectionSuccess
& .\proof.exe invsqrt.kmx invsqrt.tsv selected.raw | Tee-Object -FilePath proof.json
Assert-ReflectionSuccess
& .\proof.exe q36.kmx invsqrt.tsv narrow.raw | Tee-Object -FilePath q36_proof.json
Assert-ReflectionSuccess
& .\proof.exe q35.kmx invsqrt.tsv narrow35.raw | Tee-Object -FilePath q35_proof.json
Assert-ReflectionSuccess
Assert-EqualReflectionFile selected.raw narrow35.raw
Assert-EqualReflectionFile selected.raw narrow.raw
Assert-EqualReflectionFile selected.raw map36.raw
Assert-EqualReflectionFile selected.raw n9_6_26_1_25_18_-1_0_0_0.raw
if(-not $NativeOnly){
    & wsl.exe -- bash verify.sh
    Assert-ReflectionSuccess
    & wsl.exe -- bash q36.sh
    Assert-ReflectionSuccess
    & wsl.exe -- bash q36.sh 35
    Assert-ReflectionSuccess
    & wsl.exe -- bash checks.sh
    Assert-ReflectionSuccess
    if($Official){
        & wsl.exe -- bash verify.sh salts-only
        Assert-ReflectionSuccess
    }
    & $Python -B audit_release.py
    Assert-ReflectionSuccess
}
