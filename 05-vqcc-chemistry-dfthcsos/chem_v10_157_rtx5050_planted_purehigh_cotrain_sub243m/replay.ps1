# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
$files=@(Get-ChildItem -LiteralPath .\checks -Filter '*.npz' | ForEach-Object {"checks/"+$_.Name})
if ($files.Length -gt 0) {
    python -B -u raw.py @files
    if ($LASTEXITCODE -ne 0) {throw 'Raw replay failed'}
}
