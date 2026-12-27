# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Path tmp,receipts -Force | Out-Null
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
foreach($name in 'schedule','coset_search','multitrace','spectral'){
    & g++.exe -std=c++20 -march=native -O3 -o "tmp\$name.exe" "$name.cpp"
    if($LASTEXITCODE){throw "C++ compile $name"}
}
& .\tmp\schedule.exe 96 > receipts\orders.csv
if($LASTEXITCODE){throw 'schedule'}
& .\tmp\coset_search.exe 128 > receipts\coset_flags.csv 2> receipts\coset_flags.log
if($LASTEXITCODE){throw 'coset search'}
& .\tmp\spectral.exe optimized > receipts\spectral.log
if($LASTEXITCODE){throw 'spectral audit'}
& .\tmp\multitrace.exe all > receipts\multitrace.csv 2> receipts\multitrace.log
if($LASTEXITCODE){throw 'multitrace'}

