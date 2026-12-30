# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
Set-Content hold.cpu 'Independent host continuation of the interrupted lock'
try {
    python -B -u hybrid.py dense15 44 24 *>> logs\hybrid.log
    Get-Content logs\hybrid.log -Tail 2
    if (Test-Path -LiteralPath work\hybrid_dense15_h2.npz) {
        python -B -u finish.py hybrid_dense15 *> logs\finish_hybrid.log
        Get-Content logs\finish_hybrid.log -Tail 3
        python -B -u raw.py checks/hybrid_dense15.npz *> logs\raw_hybrid.log
        Get-Content logs\raw_hybrid.log -Tail 3
    }
} finally {Remove-Item -LiteralPath .\hold.cpu}
