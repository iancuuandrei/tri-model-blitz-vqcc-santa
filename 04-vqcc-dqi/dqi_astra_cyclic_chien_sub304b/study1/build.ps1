# SPDX-License-Identifier: Apache-2.0
param(
    [Parameter(Mandatory=$true)][string]$Project,
    [switch]$Verify,
    [switch]$VerifyOnly,
    [switch]$CheckOnly,
    [switch]$GoogleOnly,
    [switch]$AnonymousStorage,
    [ValidateSet('0','1','2')][string[]]$Draws=@('0','1','2'),
    [switch]$Search,
    [string]$SolverPython='python'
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
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
function Assert-DecoderStep([string]$Name) {
    if ($LASTEXITCODE -ne 0) {throw "Failed at $Name"}
}
Set-Location -LiteralPath $driver
New-Item -ItemType Directory -Force -Path .\tmp, .\receipts | Out-Null
if ($Search) {
    Push-Location -LiteralPath (Join-Path $root 'research')
    try {
        g++ -std=c++20 -O3 -march=native -static -o cross_search.exe cross_search.cpp
        Assert-DecoderStep 'C++ field enumeration compiler'
        .\cross_search.exe | Set-Content -Encoding utf8 frames.jsonl
        Assert-DecoderStep 'C++ field enumeration'
        g++ -std=c++20 -O3 -march=native -static -o mixed_scan.exe mixed_scan.cpp
        Assert-DecoderStep 'matrix scan compiler'
        & $SolverPython -Bu ranklab.py
        Assert-DecoderStep 'cross-rank search and SAT witness identity'
        & $SolverPython -Bu code_bounds.py
        Assert-DecoderStep 'coding bounds'
        & $SolverPython -Bu mixed_search.py
        Assert-DecoderStep 'dictionary and direct SAT'
        & $SolverPython -Bu verify_lifts.py
        Assert-DecoderStep 'full polarized lift'
        & $SolverPython -Bu applications.py
        Assert-DecoderStep 'base changes and correction costs'
        & $SolverPython -Bu place_spaces.py
        Assert-DecoderStep 'pointwise tensor proof'
        g++ -std=c++20 -O3 -march=native -static -o one_sided.exe one_sided.cpp
        Assert-DecoderStep 'one-sided compiler'
        .\one_sided.exe | Set-Content -Encoding utf8 results\one_sided.json
        Assert-DecoderStep 'one-sided scan'
        $one=Get-Content 'results\one_sided.json' -Raw | ConvertFrom-Json
        if ($one.mixed_cover -ne 0 -or $one.pure_compatible -ne 0) {throw 'Inspect the new one-sided witness'}
        g++ -std=c++20 -O3 -march=native -static -o span80.exe span80.cpp
        Assert-DecoderStep 'Wronskian scan compiler'
        & $SolverPython -Bu wronskian.py
        Assert-DecoderStep 'rank-two completion'
        & $SolverPython -Bu lp_bounds.py
        Assert-DecoderStep 'integer inequalities'
    } finally { Pop-Location }
}
if (-not ($VerifyOnly -or $CheckOnly -or $GoogleOnly)) {
    if ((Test-Path .\stack) -or (Test-Path .\fusion)) { throw 'Build in a fresh extraction.' }
    python -B prepare.py fusion --early
    Assert-DecoderStep 'arithmetic fixtures'
    python -B prepare.py stack --early
    Assert-DecoderStep 'compiler inputs'
    python -B neon_init_v2.py stack
    Assert-DecoderStep 'phase and reciprocal kernels'
    python -B extract_opt.py stack
    Assert-DecoderStep 'factor schedule and hoist'
    wsl.exe -e bash limit.sh receipts/macros bash -ec 'python -Bu jet_macros.py > jet.log && python -Bu test_jet.py > jet_test.log'
    Assert-DecoderStep 'macro equivalence tests'
    wsl.exe -e bash limit.sh receipts/compiler bash -ec 'python -Bu stack/run.py > stack/emission.log 2>&1'
    Assert-DecoderStep 'native circuit emission'
    python -Bu local_lower.py stack > stack/lower.log
    Assert-DecoderStep 'local IR lowering'
}
$choice=Get-Content .\stack\lowering.json -Raw | ConvertFrom-Json
$circuit=$choice.selected
$record=Get-Content ([System.IO.Path]::ChangeExtension($circuit,'.resources.json')) -Raw | ConvertFrom-Json
if ($record.Q -ne 889 -or $record.static_T -ge 330936) {throw 'Check the width and static gate count'}
$identity=(Get-FileHash -LiteralPath $circuit -Algorithm SHA256).Hash.ToLowerInvariant()
if ($record.sha256 -ne $identity -or $choice.sha256 -ne $identity) {throw 'Digest mismatch'}
$ref=Join-Path $root 'expected.sha256'
if ((Test-Path $ref) -and (Get-Content $ref -Raw).Trim() -ne $identity) {throw 'Unexpected build digest'}
if (-not $VerifyOnly) {
    $final=Join-Path $root 'dqi.kmb'
    if (-not (Test-Path -LiteralPath $final)) {Copy-Item -LiteralPath $circuit -Destination $final}
    if ((Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant() -ne $identity) {throw 'Export digest mismatch'}
}
Write-Output "Circuit identity $identity at Q=$($record.Q) and $($record.static_T) static gates"
if ($Verify -or $VerifyOnly) {
    $linux=$circuit.Replace('\','/')
    wsl.exe -e bash verify-limit.sh receipts/smoke python -Bu validate.py smoke $linux receipts/candidate --threads 2
    Assert-DecoderStep '4,096-shot engine smoke test'
    wsl.exe -e bash verify-limit.sh receipts/engine python -Bu validate.py sweep $linux receipts/candidate --threads 2
    Assert-DecoderStep 'five engine draws'
}
if ($Verify -or $VerifyOnly -or $GoogleOnly) {
    $linux=$circuit.Replace('\','/')
    $runtime=@()
    if ($AnonymousStorage) {
        wsl.exe -e bash verify-limit.sh receipts/anon-build g++ -O2 -Wall -std=c++20 -fPIC -shared -pthread anon_storage.cc -o tmp/anon_storage.so
        Assert-DecoderStep 'C++ temporary allocation policy'
        $runtime=@('env','LD_PRELOAD=./tmp/anon_storage.so')
    }
    foreach ($draw in $Draws) {
        $receipt=Join-Path $driver "receipts\candidate\official-$draw.json"
        if (Test-Path -LiteralPath $receipt) {
            $saved=Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
            if ($saved.circuit_sha256 -ne $identity -or $saved.verified_shots -ne 102400) {throw "Unrelated receipt for draw $draw"}
            Write-Output "Preserving the existing receipt for draw $draw."
            continue
        }
        wsl.exe -e bash verify-limit.sh "receipts/draw-$draw" @runtime python -Bu validate.py official $linux receipts/candidate --threads 2 --draws $draw
        Assert-DecoderStep "official draw $draw"
    }
}
