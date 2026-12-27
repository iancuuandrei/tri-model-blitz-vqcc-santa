# SPDX-License-Identifier: Apache-2.0
param(
  [string]$Project='D:\tri-model-blitz\04-google-quantum-vqcc',
  [switch]$Verify,
  [switch]$Diagnostics
)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$driver=Join-Path $root '04-google-quantum-vqcc\sota_strike\dqi_astra_q900_17k_gap'
$env:VQCC_HOST=(Resolve-Path -LiteralPath $Project).Path
$env:WSLENV='VQCC_HOST/p'
$env:TMP=Join-Path $driver 'tmp'
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
Set-Location -LiteralPath $driver
if ((Test-Path .\stack) -or (Test-Path .\fusion)) { throw 'Extract the source into an unused directory.' }
New-Item -ItemType Directory -Force -Path .\tmp, .\receipts | Out-Null
function Assert-ExtractorStep([string]$Name) {
    if ($LASTEXITCODE -ne 0) {throw "Failed at $Name"}
}
python -B prepare.py fusion --early
Assert-ExtractorStep 'arithmetic fixtures'
python -B prepare.py stack --early
Assert-ExtractorStep 'compiler inputs'
python -B init_stack.py stack
Assert-ExtractorStep 'linking'
python -B stack_config.py
Assert-ExtractorStep 'phase and reciprocal kernels'
python -B extract_opt.py stack
Assert-ExtractorStep 'factor schedule and hoist'
wsl.exe -e bash limit.sh receipts/macros bash -ec 'python -Bu jet_macros.py > jet.log && python -Bu test_jet.py > jet_test.log'
Assert-ExtractorStep 'jet emission and equivalence'
wsl.exe -e bash limit.sh receipts/compiler bash -ec 'python -uB stack/run.py > stack/emission.log 2>&1'
Assert-ExtractorStep 'native circuit emission'
python -Bu local_lower.py stack > stack/lower.log
Assert-ExtractorStep 'local IR lowering'
$record=Get-Content .\stack\local\first.resources.json -Raw | ConvertFrom-Json
if ($record.Q -ne 889 -or $record.static_T -ne 332149) {throw 'Unexpected gate count or width'}
$final=Join-Path $root 'dqi.kmb'
Copy-Item -LiteralPath .\stack\local\first.kmb -Destination $final
$identity=(Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant()
if ($record.sha256 -ne $identity) {throw 'Digest mismatch'}
Write-Output "Rebuilt $final $identity"
if ($Verify) {
    wsl.exe -e bash limit.sh receipts/engine python -Bu validate.py sweep stack/local/first.kmb receipts/candidate --threads 3
    Assert-ExtractorStep 'Rust cross-checks'
    $prescreen=Get-Content .\receipts\candidate\sweep.json -Raw | ConvertFrom-Json
    if ($prescreen.errors -ne 0) {throw 'Nonzero prescreen failures'}
    wsl.exe -e bash limit.sh receipts/official python -Bu validate.py official stack/local/first.kmb receipts/candidate --threads 3
    Assert-ExtractorStep 'official verification'
    python -Bu account.py compile stack/local/first.kmb receipts/candidate_counts
    Assert-ExtractorStep 'classical dependencies'
    wsl.exe -e bash limit.sh receipts/replay python -Bu account.py salts stack/local/first.kmb receipts/candidate_counts receipts/candidate
    Assert-ExtractorStep 'stage totals'
}
if ($Diagnostics) {
    wsl.exe -e bash limit.sh receipts/units bash -ec 'python -Bu test_arithmetic.py > arithmetic.log && python -Bu test_pair.py > pair.log && python -Bu check_phase.py > check_phase.log && python -Bu test_phase6.py > phase6.log'
    Assert-ExtractorStep 'field tests'
    python -B rank_window.py
    Assert-ExtractorStep 'fixed-span search'
    g++ -std=c++20 -O3 -march=native -shared -static .\controls.cpp -o .\tmp\controls.dll
    Assert-ExtractorStep 'pair scan compiler'
    g++ -std=c++20 -O3 -march=native -shared -static .\spaces.cpp -o .\tmp\spaces.dll
    Assert-ExtractorStep 'idle window compiler'
    python -B spaces.py stack/local/first.kmb
    Assert-ExtractorStep 'space scan'
    if ($Verify) {
        rustc --edition=2021 -O -C codegen-units=1 -C target-cpu=native -C debuginfo=0 -o tmp/guard_replay.exe guard_replay.rs
        Assert-ExtractorStep 'per-operation counter'
        python -B gate_profile.py candidate
        Assert-ExtractorStep 'call profiles'
    }
}
