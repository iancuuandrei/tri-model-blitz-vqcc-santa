# SPDX-License-Identifier: Apache-2.0
param(
 [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
 [string]$Project='D:\tri-model-blitz\04-google-quantum-vqcc',
 [switch]$Verify,[switch]$ReplaySearch,[switch]$Native,[switch]$Prepared,[string]$NativeDir
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONHASHSEED='0'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:VQCC_NATIVE_BUILD=if ($Native) {'1'} else {'0'}
$env:VQCC_OFFICIAL=Join-Path $Project 'data\official'
$env:VQCC_VENV=Join-Path $Project '.venv'
$env:WSLENV="VQCC_OFFICIAL/p:VQCC_VENV/p"
New-Item -ItemType Directory -Force -Path 'tmp','receipts' | Out-Null
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
function Test-CompilerProcess([string]$StepName) {
    if ($LASTEXITCODE -ne 0) {throw "Failure in $StepName ($LASTEXITCODE)"}
}
if ($ReplaySearch) {
    & $Python -Bu sat_prove_polarized_gf16_r5.py > receipts/sat.log
    Test-CompilerProcess 'native SAT and flip search'
    & $Python -Bu bind_witness.py receipts/sat.log
    Test-CompilerProcess 'compiler witness identity'
    & $Python -Bu sat_polarized_gf64_and_sqpair.py > receipts/multi.log
    Test-CompilerProcess 'paired-output searches'
    & $Python -Bu replay_minor.py > receipts/minor.json
    Test-CompilerProcess 'native C++ square-pair search'
    & $Python -Bu site_audit.py > receipts/site_audit.json
    Test-CompilerProcess 'site model'
}
& $Python -Bu polar24.py > receipts/polar24.json
Test-CompilerProcess '24-bit polar map'
& $Python -Bu test_seams.py > receipts/seams.json
Test-CompilerProcess 'polynomial handoffs'
& $Python -Bu test_changes.py
Test-CompilerProcess 'terminal flags'
if (-not $Prepared) {
    & $Python -Bu native_prep.py
    Test-CompilerProcess 'pinned source'
}
if ($Native) {
    if (!$NativeDir) {
        & $Python -Bu build_native.py > receipts/native-compiler.log 2>&1
        Test-CompilerProcess 'native Kickmix'
        $NativeDir=Join-Path $PSScriptRoot 'tmp/native_src'
    }
    $env:PYTHONPATH=$NativeDir
    & $Python -Bu native_stage.py > receipts/native-stage.log 2>&1
    Test-CompilerProcess 'native source staging'
    & $Python -Bu native_emit.py > receipts/emission.log 2>&1
    Test-CompilerProcess 'native emission'
    & $Python -Bu correction_space.py > receipts/correction-space.json
    Test-CompilerProcess 'quadratic correction spaces'
    & $Python -Bu test_polar24.py > receipts/native-polar24.json
    Test-CompilerProcess 'dirty-target GF4'
    & $Python -Bu test_jet.py > receipts/native-jet.log
    Test-CompilerProcess 'Hermite macro equivalence'
} else {
    wsl.exe -e bash limit.sh bash emit.sh > receipts/emission.log 2>&1
    Test-CompilerProcess 'fresh IR and decoder'
    & $Python -uB local_lower.py stack > receipts/lower.log
    Test-CompilerProcess 'Windows lowering'
}
$member=(Get-Content -Raw -LiteralPath 'stack/lowering.json' | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
if (Test-Path -LiteralPath 'EXPECTED.sha256') {
    $expected=(Get-Content -LiteralPath 'EXPECTED.sha256' -Raw).Trim()
    if ($actual -ne $expected) { throw "Byte reproduction failed $actual versus $expected" }
}
Write-Output "$member SHA256 $actual"
if ($Verify) {
    & .\qualify.ps1 -Project $Project -Mode sweep
    & .\qualify.ps1 -Project $Project -Mode official
    & $Python -Bu report_runs.py
    Test-CompilerProcess 'reconcile every draw'
}
