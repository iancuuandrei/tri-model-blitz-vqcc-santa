# SPDX-License-Identifier: Apache-2.0
# Run in a new PowerShell process. The official simulator itself runs in WSL.
param([ValidateSet("data","pair","quartet","compact","audit","measure","receipts")][string]$Task)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:BASE = (Resolve-Path -LiteralPath '..\..').Path
$env:ISLAND = $PSScriptRoot
$env:OFFICIAL = Join-Path $env:BASE 'data\official'
$env:SAMPLE = Join-Path $env:OFFICIAL 'sample_submission\dfthcsos'
$env:VERIFY = Join-Path $env:OFFICIAL 'verifiers\dfthcsos\verify.py'
$env:PYTHONPATH = "$env:OFFICIAL\verifiers;$PSScriptRoot"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TMP = $env:TEMP = $env:HOME = $env:USERPROFILE = $PSScriptRoot
switch ($Task) {
    "data"     { python -B -u reference_data.py }
    "pair"     { python -B -u search.py }
    "quartet"  { python -B -u champion.py }
    "compact"  { python -B -u champion.py --compact }
    "audit"    { python -B -u check_oracles.py }
    "measure"  {
        python -B -u ablate.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        python -B -u octet.py
    }
    "receipts" { python -B -u receipts.py }
}
exit $LASTEXITCODE
