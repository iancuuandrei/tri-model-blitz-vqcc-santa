# SPDX-License-Identifier: Apache-2.0
param([string]$Out='synth.exe')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:TEMP=$PSScriptRoot
$env:TMP=$PSScriptRoot
g++ -O3 -std=c++20 -march=native -Wall -Wextra --param=ggc-min-expand=12 --param=ggc-min-heapsize=8192 -o $Out synth.cpp
if ($LASTEXITCODE) {throw "g++ failed"}
