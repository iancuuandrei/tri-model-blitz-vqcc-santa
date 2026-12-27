# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$Base = 'D:\tri-model-blitz\04-google-quantum-vqcc',
    [switch]$Official,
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
$env:QHDL_SCRIPTS=Join-Path (Split-Path -Parent $Base) '00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts'
$env:VQCC_REFS=Split-Path -Parent (Split-Path -Parent $env:QHDL_SCRIPTS)
$env:T=Split-Path -Parent $env:QHDL_SCRIPTS
$env:TMP=Join-Path $PSScriptRoot tmp
$env:TEMP=$env:TMP
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null
if (Test-Path -LiteralPath MANIFEST.sha256) { & $Python -B rebuild.py manifest }
$linuxBase=(wsl.exe -- wslpath -a $Base).Trim()
& $Python -B build.py --folder output
wsl.exe -- env "VQCC_BASE=$linuxBase" bash check.sh output all
& $Python -B branches.py output/invsqrt.kmx
& $Python -B proof_rewrites.py output
& $Python -B domain.py output
& $Python -B resynth.py
wsl.exe -- sha256sum --check expected.sha256
if ($Refit) {
    g++.exe -std=c++17 -O3 -march=native -static -shared screen.cpp -o tmp\screen.dll
    & $Python -B recalibrate.py
    & $Python -B rankfit.py
    & $Python -B class_opt.py
    & $Python -B factor_signs.py
    & $Python -B residue_search.py
    & $Python -B sat_residue.py
}
if ($Official) {
    & $Python -B build.py --folder rebuild
    wsl.exe -- env "VQCC_BASE=$linuxBase" bash check.sh rebuild
    wsl.exe -- env "VQCC_BASE=$linuxBase" bash -c 'ulimit -v 3145728 && exec "$VQCC_BASE/.venv/bin/python" -B certify.py'
}
