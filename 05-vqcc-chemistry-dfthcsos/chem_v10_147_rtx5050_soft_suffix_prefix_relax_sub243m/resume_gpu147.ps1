# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TITAN_OUTPUT=Join-Path $PSScriptRoot 'runs_resume'
$gpuLog='receipts\resume_idle.csv'
if ((Test-Path 'receipts\after_r7.csv') -or (Test-Path 'receipts\before_r7.csv')) { throw 'Resume already started' }
if (Get-ChildItem 'exports\extra*.npz' -ErrorAction SilentlyContinue) { throw 'Recheck saved extra waves' }
if (([IO.File]::ReadAllBytes((Resolve-Path 'receipts\extra37b8.screen.json').Path) | Where-Object {$_ -ne 0}).Count) { throw 'Recheck existing screen' }
$limit=(Get-Date).AddMinutes(6)
do {
    $usage=nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits -i 0
    Add-Content -LiteralPath $gpuLog -Value $usage
    $time,$used,$free=$usage.Split(',')
    if ([int]$used -eq 0 -and [int]$free -ge 5200) {
        & .\go147.ps1 r7 'extra37 extra35'
        exit $LASTEXITCODE
    }
    Start-Sleep -Seconds 8
} while ((Get-Date) -lt $limit)
Write-Output 'Still occupied. No worker started.'
exit 8
