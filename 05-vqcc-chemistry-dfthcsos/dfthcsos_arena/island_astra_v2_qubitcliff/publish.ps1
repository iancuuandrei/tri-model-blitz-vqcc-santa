# SPDX-License-Identifier: Apache-2.0
# Promote the cheaper verified candidate and build a hash-checked ZIP.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$here = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$primary = Join-Path $here 'submission_cliff'
$control = Join-Path $here 'candidate26'
$proposed = Join-Path $here 'candidate24'
$receipts = @((Get-Content -Raw -LiteralPath 'verified.json' | ConvertFrom-Json),
              (Get-Content -Raw -LiteralPath 'verified24.json' | ConvertFrom-Json))
if ($receipts[0].status -ne 'PASS' -or $receipts[1].status -ne 'PASS') {
    throw 'Both unmodified verification receipts must report PASS.'
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:TMP = $env:TEMP = $env:HOME = $env:USERPROFILE = $here
foreach ($target in @($primary,$control,$proposed)) {
    if (Test-Path -LiteralPath $target) {
        $item = Get-Item -LiteralPath $target -Force
        if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            ($item.Parent.FullName -ne $here) -or ((Resolve-Path -LiteralPath $target).Path -ne $target)) {
            throw "Unexpected directory $target"
        }
    }
}
if ($receipts[1].score -lt $receipts[0].score -and (Test-Path -LiteralPath $proposed)) {
    if (Test-Path -LiteralPath $control) { throw 'Existing candidate26 directory would collide.' }
    python -B -c "from finalize import *; verify_receipt(Path('submission_cliff'),read('verified.json'),read('submission_cliff_circuits.json')); verify_receipt(Path('candidate24'),read('verified24.json'),read('candidate24_circuits.json'))"
    if ($LASTEXITCODE -ne 0) { throw 'Candidate receipt integrity check failed.' }
    Rename-Item -LiteralPath $primary -NewName 'candidate26'
    try {
        Rename-Item -LiteralPath $proposed -NewName 'submission_cliff'
    } catch {
        Rename-Item -LiteralPath $control -NewName 'submission_cliff'
        throw
    }
}
python -B finalize.py
if ($LASTEXITCODE -ne 0) { throw 'Final verification of the archive failed.' }
python -B report.py
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
