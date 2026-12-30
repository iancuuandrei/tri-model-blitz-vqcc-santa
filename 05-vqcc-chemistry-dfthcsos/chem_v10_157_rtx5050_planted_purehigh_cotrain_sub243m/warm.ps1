# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
while (!(Test-Path -LiteralPath work\dense15_h2.npz) -and !(Test-Path -LiteralPath halt)) {
    $file="logs\queue_$([DateTime]::Now.Ticks).log"
    & $py -u -B warm.py 'dense15,254,68,135' *> $file
    if ($LASTEXITCODE -ne 0) {Get-Content $file -Tail 10;throw 'Worker failed'}
}
nvidia-smi --query-gpu=memory.used --format=csv
