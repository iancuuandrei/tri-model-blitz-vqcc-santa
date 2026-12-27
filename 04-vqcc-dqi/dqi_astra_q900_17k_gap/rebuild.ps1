# SPDX-License-Identifier: Apache-2.0
# Run in a new copy of the experiment, inside the extracted two-tree layout.
param([switch]$WithControls)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if ((Test-Path -LiteralPath .\fusion) -or (Test-Path -LiteralPath .\stack)) {throw 'Use a fresh extraction. Existing evidence is preserved.'}
New-Item -ItemType Directory -Force -Path .\tmp, .\receipts | Out-Null
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
function Assert-GapBuildStep($StepName) {
    if ($LASTEXITCODE -ne 0) {throw "Failed at $StepName"}
}
python -B prepare.py fusion --early
Assert-GapBuildStep 'pinned source and official digests'
wsl.exe -e bash scope.sh bash -ec 'python -B test_arithmetic.py > arithmetic.log && python -B test_pair.py > pair.log && python -B compile_macros.py > macros.log && python -B check_phase.py > check_phase.log && python -B jet_macros.py > jet.log && python -B test_jet.py > jet_test.log'
Assert-GapBuildStep 'arithmetic checks and fresh IR macros'
if ($WithControls) {
    python -B bootstrap.py fusion
    Assert-GapBuildStep 'control bootstrap'
    python -B configure.py
    Assert-GapBuildStep 'control hooks'
    wsl.exe -e bash scope.sh bash -ec 'python -uB fusion/run.py > fusion/emission.log 2>&1'
    Assert-GapBuildStep 'control compiler'
    & .\qualify.ps1
    Assert-GapBuildStep 'control prescreen'
    g++ -std=c++20 -O3 -march=native -shared -static .\controls.cpp -o .\tmp\controls.dll
    Assert-GapBuildStep 'column proof helper'
    python -Bu rank_cache.py fusion --emit > q900_build.log
    Assert-GapBuildStep 'cache and width ablation'
    wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py smoke fusion/ablation/q900.kmb receipts/ablation --threads 1 > q900_smoke.log'
    Assert-GapBuildStep '900-qubit smoke test'
}
& .\stack.ps1
Assert-GapBuildStep 'combined compiler and prescreen'
wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py official stack/local/first.kmb receipts/combined --threads 3 > official.log 2>&1'
Assert-GapBuildStep 'official runs'
python -Bu account.py compile stack/local/first.kmb receipts/combined_counts
Assert-GapBuildStep 'charge dependency analysis'
wsl.exe -e bash scope.sh python -uB account.py audit stack/local/first.kmb receipts/combined_counts receipts/combined/official-0.json
Assert-GapBuildStep 'stage totals'
python -B summarize.py
Assert-GapBuildStep 'summary'


if ($WithControls) {
    python -Bu rank_cache.py stack --emit > stack/q900_build.log
    Assert-GapBuildStep 'combined 900-qubit ablation'
    wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py sweep stack/ablation/q900.kmb receipts/combined900 --threads 3 > stack/q900_screen.log 2>&1'
    Assert-GapBuildStep 'combined ablation verification'
    wsl.exe -e bash scope.sh bash -ec 'python -uB validate.py official stack/ablation/q900.kmb receipts/combined900 --threads 3 > stack/q900_official.log 2>&1'
    Assert-GapBuildStep 'combined 900-qubit official draws'
    & .\audit900.ps1
    Assert-GapBuildStep 'study report'
}
