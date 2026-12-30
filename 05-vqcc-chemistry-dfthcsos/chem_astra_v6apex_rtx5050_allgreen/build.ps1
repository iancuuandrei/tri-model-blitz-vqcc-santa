# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
g++ -std=c++17 -O3 -march=native -shared -pthread -static -o trellis.dll trellis.cpp
if ($LASTEXITCODE) {throw "trellis build failed"}
g++ -std=c++17 -O3 -march=native -shared -pthread -static -o involution61.dll involution61.cpp
if ($LASTEXITCODE) {throw "counting engine build failed"}
