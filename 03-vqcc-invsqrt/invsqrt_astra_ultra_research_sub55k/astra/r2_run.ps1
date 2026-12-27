$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
function Invoke-RoundTwoScript([string]$programName,[string[]]$extraArguments=@()) {
    python -B -u "$programName.py" @extraArguments
    if ($LASTEXITCODE -ne 0) {throw "Failure in $programName"}
}
# Isolate from the first report. No Round 1 builder or assertion file gets rewritten.
foreach ($prog in @('r2_prefix','r2_branches','r2_gain','r2_mixed_math','r2_decoder','r2_replay','r2_rank','r2_rankcheck')) {
    Invoke-RoundTwoScript $prog
}
$dll=Join-Path $PSScriptRoot 'r2_replay.dll'
if (Test-Path -LiteralPath $dll) {Remove-Item -LiteralPath $dll}
if (Test-Path -LiteralPath '../receipts/pade_obstruction.json') {
    Invoke-RoundTwoScript r2_pade
    Invoke-RoundTwoScript r2_wrap
}
Invoke-RoundTwoScript r2_taper_proof
Invoke-RoundTwoScript r2_validate
if ((Test-Path -LiteralPath '../research/one_div.py') -and (Test-Path -LiteralPath '../r69/core.py')) {
    Invoke-RoundTwoScript r2_pole_run
    Invoke-RoundTwoScript r2_pole_run @('--native')
}
if (Test-Path -LiteralPath 'SHA256SUMS.txt') {Invoke-RoundTwoScript r2_audit}
