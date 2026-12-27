# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$Base='D:\tri-model-blitz\04-google-quantum-vqcc',
    [switch]$Verify,
    [switch]$Refit
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null
& $Python -B rebuild.py manifest
& $Python -B build.py --folder output
& $Python -B ledger.py output
& $Python -B rebuild.py
& $Python -B verify_logic.py
& $Python -B edges.py
if ($Refit) {
    g++.exe -std=c++17 -O3 -march=native -static -shared screen.cpp -o tmp\screen.dll
    & $Python -B find_support.py
    & $Python -B newproj.py
}
if ($Verify) {
    $env:QHDL_SCRIPTS=Join-Path (Split-Path -Parent $Base) '00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts'
    $env:VQCC_REFS=Split-Path -Parent (Split-Path -Parent $env:QHDL_SCRIPTS)
    $env:T=Split-Path -Parent $env:QHDL_SCRIPTS
    $linuxBase=(wsl.exe --exec wslpath -a $Base).Trim()
    wsl.exe -- env "VQCC_BASE=$linuxBase" bash check.sh output all
    & $Python -B proof_rewrites.py output
    & $Python -B branches.py output/invsqrt.kmx
    & $Python -B domain.py output
    & $Python -B audit_cost.py output
    & $Python -B rebuild.py
}
