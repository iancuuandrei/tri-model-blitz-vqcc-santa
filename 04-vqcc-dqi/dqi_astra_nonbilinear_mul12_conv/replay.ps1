# SPDX-License-Identifier: Apache-2.0
# Run after fresh.ps1 in the same folder.
param([switch]$Search,[switch]$Official)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py=(Resolve-Path '..\..\..\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe').Path
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
function Invoke-VerifiedPython {
    & $py -uB @args
    if ($LASTEXITCODE){throw "Python failed $args"}
}
function Build-NativeGateTool([string]$Source,[string]$Dest){
    g++ -O3 -march=native -std=c++20 $Source -o $Dest
    if ($LASTEXITCODE){throw "Compilation failed $Source"}
}
if (!(Test-Path .\search)){New-Item .\search -ItemType Directory | Out-Null}
Build-NativeGateTool .\all_pairs.cpp .\tmp\all_pairs.exe
Invoke-VerifiedPython test_coupled_direct.py
Invoke-VerifiedPython bound.py
Invoke-VerifiedPython distance.py
Invoke-VerifiedPython orbit.py
Build-NativeGateTool .\orbit_cover.cpp .\tmp\cover.exe
.\tmp\cover.exe > .\search\cover.log
if ($LASTEXITCODE){throw 'orbit enumeration'}
.\tmp\cover.exe swap > .\search\cover-swap.log
if ($LASTEXITCODE){throw 'transposed orbit enumeration'}
Build-NativeGateTool .\restrict64.cpp .\tmp\restrict64.exe
Invoke-VerifiedPython orbit_seeds.py
Invoke-VerifiedPython lift64.py
Invoke-VerifiedPython verify_lifts.py
if ($Search){
    Build-NativeGateTool .\avx.cpp .\tmp\avx.exe
    Invoke-VerifiedPython walk.py 20000000
    Invoke-VerifiedPython direct_sat.py
    Invoke-VerifiedPython depth2.py
}
Build-NativeGateTool .\kmbsim.cpp .\tmp\kmbsim.exe
Invoke-VerifiedPython smoke.py dqi.kmb receipts
.\engine.ps1
if ($LASTEXITCODE){throw 'Rust build'}
Invoke-VerifiedPython prescreen.py dqi.kmb receipts
Invoke-VerifiedPython wide_sim.py
if ($Official){
    .\verify_official.ps1
    if ($LASTEXITCODE){throw 'Official verifier'}
}
rustc --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o .\tmp\guard_replay.exe .\guard_replay.rs
if ($LASTEXITCODE){throw 'Rust guard-counter build'}
Invoke-VerifiedPython stage_delta.py
Invoke-VerifiedPython audit_result.py
