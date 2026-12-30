# SPDX-License-Identifier: Apache-2.0
# Run only after the previous invocation has ended. Resumes the atomic lock checkpoint.
. .\env.ps1
& .\queue.ps1
if (!(Test-Path -LiteralPath 'work\dense15_h2.npz')) {Write-Output 'GPU unavailable. Checkpoint retained.'; return}
$env:CUDA_VISIBLE_DEVICES='-1'
if (!(Test-Path -LiteralPath 'checks\dense15.npz')) {
    python -B -u finish.py dense15
    if ($LASTEXITCODE -ne 0) {throw 'Dense table recovery failed'}
}
if (!(Test-Path -LiteralPath 'receipts\angle_dense15.json')) {
    python -B -u raw.py checks/dense15.npz
    if ($LASTEXITCODE -ne 0) {throw 'Raw dense replay failed'}
}
if (!(Test-Path -LiteralPath 'receipts\angle_H1-dense15.json')) {& .\screen.ps1 dense15}
. .\env.ps1
python -B report.py
if ($LASTEXITCODE -ne 0) {throw 'Check the raw replay for promotion eligibility before packaging'}
python -B hashes.py
