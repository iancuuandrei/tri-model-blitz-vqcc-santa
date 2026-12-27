# SPDX-License-Identifier: Apache-2.0
param(
    [string] $Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch] $ProfileBaselines
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
function Invoke-StudyCode([string] $ScriptName) {
    & $Python -uB $ScriptName
    if ($LASTEXITCODE) {throw "Study failed in $ScriptName"}
}
g++.exe -std=c++20 -O3 -march=native -static -o chien.exe chien.cpp
if ($LASTEXITCODE) {throw 'Chien compilation failed'}
.\chien.exe 128 1> gauge.csv 2> fft_audit.txt
if ($LASTEXITCODE) {throw 'FFT or gauge check failed'}
g++.exe -std=c++20 -O3 -march=native -static -o jet_model.exe jet_model.cpp
if ($LASTEXITCODE) {throw 'Series model compilation failed'}
.\jet_model.exe 16 1> jet_curve.csv 2> jet_audit.txt
if ($LASTEXITCODE) {throw 'Series model failed'}
foreach ($file in 'rank_search.py','leaf_search.py','batch_check.py','width_proof.py') {
    Invoke-StudyCode $file
}
if ($ProfileBaselines) {
    New-Item -ItemType Directory -Force -Path .\tmp | Out-Null
    g++.exe -std=c++20 -O3 -shared -static -o profile.dll profile.cpp
    if ($LASTEXITCODE) {throw 'Profile compilation failed'}
    rustc.exe --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp/guard_replay.exe guard_replay.rs
    if ($LASTEXITCODE) {throw 'Counter compilation failed'}
    Invoke-StudyCode 'profile.py'
    Invoke-StudyCode 'audit_cost.py'
}
if (Test-Path -LiteralPath .\wave2_gates.csv) {
    Invoke-StudyCode 'untagged.py'
    Invoke-StudyCode 'report.py'
}
Invoke-StudyCode 'selfcheck.py'