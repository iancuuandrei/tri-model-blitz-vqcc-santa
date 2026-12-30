# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
function Invoke-VerifiedPython([string[]]$Arguments) {
    & python -B -u @Arguments
    if ($LASTEXITCODE -ne 0) {throw "Failure in $($Arguments[0])"}
}
foreach($key in @('J1_k3','B1_k3')) {
    if (!(Test-Path -LiteralPath "exports/$key.npz")) {throw "Incomplete export $key"}
    if (!(Test-Path -LiteralPath "receipts/raw_$key.json")) {Invoke-VerifiedPython @('check132.py',$key)}
    $receipt=Get-Content -Raw -LiteralPath "receipts/raw_$key.json" | ConvertFrom-Json
    if ($receipt.checks[1].strict_pass) {throw "Eligible for native compilation $key"}
    foreach ($pair in @(@('floors132.py','floors'),@('block_floor.py','block'),@('bound132.py','bound'))) {
        if (!(Test-Path -LiteralPath "receipts/${key}_$($pair[1]).json")) {Invoke-VerifiedPython @($pair[0],$key)}
    }
}
Invoke-VerifiedPython @('report132.py')
Invoke-VerifiedPython @('chart132.py')
Invoke-VerifiedPython @('manifest132.py')
Invoke-VerifiedPython @('manifest132.py','--verify')

