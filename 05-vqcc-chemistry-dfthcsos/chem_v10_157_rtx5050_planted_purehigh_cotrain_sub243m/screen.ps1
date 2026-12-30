# SPDX-License-Identifier: Apache-2.0
param([string]$Source='dense15')
. .\env.ps1
$marker=Join-Path $PSScriptRoot 'hold.cpu'
Set-Content -LiteralPath $marker 'Isolated CPU compression and raw readback'
try {
    & .\bank.ps1 $Source *> "logs\bank_$Source.log"
    Set-Location -LiteralPath $PSScriptRoot
    Get-Content "logs\bank_$Source.log" -Tail 8
    if (Test-Path -LiteralPath "checks\H1-$Source.npz") {
        . .\env.ps1
        $env:CUDA_VISIBLE_DEVICES='-1'
        python -B -u raw.py "checks/H1-$Source.npz" *> "logs\raw_bank_$Source.log"
        Get-Content "logs\raw_bank_$Source.log" -Tail 4
    }
} finally {Remove-Item -LiteralPath $marker}
