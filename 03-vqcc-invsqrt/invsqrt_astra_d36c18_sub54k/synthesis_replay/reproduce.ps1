# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch]$Synthesis,
    [switch]$Verify,
    [switch]$Proof
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
New-Item -ItemType Directory -Force -Path tmp | Out-Null
if ($Synthesis) {
    g++.exe -std=c++17 -O3 -march=native -static -shared screen.cpp -o tmp\screen.dll
    g++.exe -std=c++17 -O3 -march=native -static -shared intervals.cpp -o tmp\intervals.dll
    & $Python -B refit.py
    & $Python -B alternatives.py
    & $Python -B decisions.py
    & $Python -B synth_lift.py
    & $Python -B resynth.py
}
& $Python -B build.py
$expected = (Get-Content -LiteralPath 'expected.sha256' -Raw).Split(' ')[0]
$actual = (Get-FileHash -LiteralPath 'output\invsqrt.kmb' -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw "KMB digest mismatch $actual" }
Write-Output "KMB byte identity verified $actual"
& $Python -B test_route.py
& $Python -B witness.py
if ($Proof) { & $Python -B prove.py }
if ($Verify) { wsl.exe -e bash check.sh output all }
