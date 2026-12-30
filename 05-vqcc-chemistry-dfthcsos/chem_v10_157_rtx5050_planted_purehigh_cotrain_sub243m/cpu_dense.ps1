# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
Set-Content hold.cpu 'Pausing GPU scheduler during CPU-only dense fallback'
try {
    if (!(Test-Path -LiteralPath 'receipts\angle_P7_m16_35.json')){python -B -u raw.py checks/P7_m16_35.npz *> logs\raw_1A.log}
    if (!(Test-Path -LiteralPath 'work\cpu_dense15_h2.npz')) {python -B -u cpu157.py dense15 58 24 *>> logs\cpu_dense15.log}
    Get-Content logs\cpu_dense15.log -Tail 1
    if (Test-Path -LiteralPath 'work\cpu_dense15_h2.npz') {
        if (!(Test-Path -LiteralPath 'checks\cpu_dense15.npz')) {python -B -u finish.py cpu_dense15 *> logs\finish_cpu_dense15.log}
        Get-Content logs\finish_cpu_dense15.log -Tail 3
        if (Test-Path -LiteralPath 'checks\cpu_dense15.npz') {python -B -u raw.py checks/cpu_dense15.npz *> logs\raw_cpu_dense15.log; Get-Content logs\raw_cpu_dense15.log -Tail 1}
    }
} finally {Remove-Item -LiteralPath .\hold.cpu}
