# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch]$Refit
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE="1"
function Assert-BuildExit {
    if($LASTEXITCODE -ne 0){throw "exit $LASTEXITCODE"}
}
foreach($unit in @("kernel","proof","split")){
    & g++.exe -std=c++20 -march=native -O3 "$unit.cpp" -o "$unit.exe"
    Assert-BuildExit
}
foreach($h in @(26,25,24)){
    $env:OUTWORD="dither$h.raw"
    & .\kernel.exe 9 7 $h (29-$h) 25 3 0 2
    Assert-BuildExit
}
$env:OUTWORD=$null
if($Refit){
    & $Python -u fitfiles.py dither26 dither25 dither24
    Assert-BuildExit
    & $Python -u barriers.py
    Assert-BuildExit
    & $Python -u stream.py
    Assert-BuildExit
    & .\split.exe
    Assert-BuildExit
    & $Python -u split.py
    Assert-BuildExit
}
& $Python -u select_build.py
Assert-BuildExit
& .\proof.exe invsqrt.kmx invsqrt.tsv selected.raw | Tee-Object -FilePath selected_proof.json
Assert-BuildExit
$winner=(Get-Content -Raw -LiteralPath 'selected.json' | ConvertFrom-Json).fit
$actual=(Get-FileHash -LiteralPath 'selected.raw').Hash
$expected=(Get-FileHash -LiteralPath "$winner.raw").Hash
if($actual -ne $expected){throw "Decoded word disagrees with arithmetic model"}
Write-Output "All phase words match $actual"
if($Refit){
    & $Python -u sub28.py
    Assert-BuildExit
}
& wsl.exe -- bash verify.sh
Assert-BuildExit
