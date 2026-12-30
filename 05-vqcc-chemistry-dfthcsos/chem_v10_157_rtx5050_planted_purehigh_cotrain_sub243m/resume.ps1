# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
while (!(Test-Path -LiteralPath 'work\dense15_h2.npz')) {
    if (Test-Path -LiteralPath 'halt') {return}
    $used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
    $foreign=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i 0)
    "$(Get-Date -Format o) $used $($foreign -join ',')" | Add-Content -LiteralPath logs\availability.log
    if ($used -eq 0 -and $foreign.Length -eq 0 -and !(Test-Path -LiteralPath hold.cpu)) {
        & .\queue.ps1
        if ($LASTEXITCODE -ne 0) {throw 'Queue task stopped'}
    }
    Start-Sleep -Seconds 10
}
