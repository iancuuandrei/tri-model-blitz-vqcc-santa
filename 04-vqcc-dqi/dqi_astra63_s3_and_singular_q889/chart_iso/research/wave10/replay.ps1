# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory)][string]$Python, [Parameter(Mandatory)][string]$Km)
$ErrorActionPreference='Stop'
Set-Location (Resolve-Path "$PSScriptRoot/../..")
$env:PYTHONPATH="$Km;$PWD/vendor/scripts;$PWD"
$env:TEMP="$PWD/tmp"
$env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
foreach($n in 'inv_search','inv_export','flip'){
  & g++.exe -std=c++20 -O3 -march=native -static -o "tmp/$n.exe" "$PSScriptRoot/$n.cpp"
  if($LASTEXITCODE){throw "compile $n"}
}
& ./tmp/inv_search.exe 15 > receipts/inverse_search.json
if($LASTEXITCODE){throw 'search'}
& ./tmp/inv_export.exe > tmp/gates.txt
if($LASTEXITCODE){throw 'export'}
& $Python -B "$PSScriptRoot/cut.py"
if($LASTEXITCODE){throw 'cut'}
Push-Location tmp
try {
  & ./flip.exe "$PSScriptRoot/terms.txt" 3885783451 3500000 > ../receipts/search1.jsonl
  if($LASTEXITCODE){throw 'rank walk'}
} finally {Pop-Location}
foreach($n in 'one_sided','full_midpoint','hoist6_pair'){
  if(Test-Path -LiteralPath "$PSScriptRoot/$n.py"){
    & $Python -uB "$PSScriptRoot/$n.py"
    if($LASTEXITCODE){throw $n}
  }
}
