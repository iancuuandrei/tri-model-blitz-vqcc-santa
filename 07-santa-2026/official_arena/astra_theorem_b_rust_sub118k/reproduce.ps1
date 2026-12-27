[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = (Resolve-Path '..\..').Path
$env:CARGO_TARGET_DIR = Join-Path $root 'target_thm_b'
$env:TEMP = $PSScriptRoot
$env:TMP = $PSScriptRoot
$env:RAYON_NUM_THREADS = '12'
$env:PYTHONDONTWRITEBYTECODE = '1'
$verify = Join-Path $root 'target\release\elf-calc.exe'
$puz = Join-Path $root 'data\official\puzzles.csv'
$exe = Join-Path $env:CARGO_TARGET_DIR 'release\astra-theorem-b.exe'
if ($VerifyOnly) {
    & $verify verify --input $puz --submission .\submission_theorem_b_rust.csv
    if ($LASTEXITCODE -ne 0) { throw 'Final verification failed' }
    python -B certify.py --check
    if ($LASTEXITCODE -ne 0) { throw 'Accounting failed' }
    return
}
cargo test --release -j 4 --locked --offline -- --test-threads=2
if ($LASTEXITCODE -ne 0) { throw 'Rust tests failed' }
cargo build --release -j 4 --locked --offline
if ($LASTEXITCODE -ne 0) { throw 'Rust build failed' }
function Invoke-VerifiedStage([string]$Mode,[string]$Name,[string]$From,[int]$Seed,[int]$Rounds,[int]$Width,[string]$Only='') {
    $cmdArgs=@('--mode',$Mode,'--name',$Name,'--seed',$Seed,'--rounds',$Rounds,'--width',$Width)
    if($From){$cmdArgs+=@('--from',$From)}
    if($Only){$cmdArgs+=@('--only',$Only)}
    $oldPreference=$ErrorActionPreference
    $ErrorActionPreference="Continue"
    & $exe @cmdArgs 2>&1 | Tee-Object -FilePath "$Name.log"
    $ErrorActionPreference=$oldPreference
    if($LASTEXITCODE -ne 0){throw "failed $Name"}
    & $verify verify --input $puz --submission "$Name.csv" | Tee-Object -FilePath "$Name.verify.log"
    if($LASTEXITCODE -ne 0){throw "bad verification $Name"}
}
Invoke-VerifiedStage fuse fused '' 20261225 3 5
Invoke-VerifiedStage fusion warm_lns fused 321124 8 6
Invoke-VerifiedStage theorem structured warm_lns 701 4 5 'dag_big,dag_med'
Invoke-VerifiedStage theorem living structured 702 4 4 'indep,mixed'
Invoke-VerifiedStage hybrid hybrid living 703 6 6 'mixed,dag_big,dag_med'
Invoke-VerifiedStage small boundary hybrid 704 5 5
Invoke-VerifiedStage beam repair boundary 705 2 4
Invoke-VerifiedStage walk polish repair 706 12 7
Invoke-VerifiedStage hybrid recut polish 2036 10 8 'mixed,dag_big,dag_med'
Invoke-VerifiedStage small reorder recut 2037 10 6
Invoke-VerifiedStage fusion recross reorder 2038 25 10
Invoke-VerifiedStage paid ancestors recross 2039 2 7
Invoke-VerifiedStage theorem wider ancestors 4711 8 8 'dag_big,dag_med,mixed'
Invoke-VerifiedStage beam renewed wider 4712 3 6
Invoke-VerifiedStage walk finish renewed 4713 36 10
python -B certify.py
if ($LASTEXITCODE -ne 0) { throw 'Independent audit or publication failed' }
