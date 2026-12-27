# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Project='D:\tri-model-blitz\04-google-quantum-vqcc',
    [ValidateSet('sweep','official','smoke')][string]$Mode='official',
    [int[]]$Draws=@(0,1,2)
)
Set-Location -LiteralPath $PSScriptRoot
$ErrorActionPreference='Stop'
$env:WSLENV='VQCC_OFFICIAL/p:VQCC_VENV/p'
$env:VQCC_OFFICIAL=Join-Path $Project 'data\official'
$env:VQCC_VENV=Join-Path $Project '.venv'
$build=Get-Content 'stack/lowering.json' -Raw | ConvertFrom-Json
$member=$build.selected
if ((Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant() -ne $build.sha256) {throw 'Circuit digest mismatch'}
New-Item -ItemType Directory -Force -Path 'receipts/full' | Out-Null
if ($Mode -eq 'official') {
    $failures=@()
    foreach ($draw in $Draws) {
        if ($draw -lt 0 -or $draw -gt 2) {throw 'Invalid official draw'}
        $report="receipts/full/official-$draw.json"
        if (Test-Path -LiteralPath $report) {
            $row=Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
            if ($row.circuit_sha256 -ne $build.sha256 -or $row.verified_shots -ne 102400) {throw 'Stale verifier report'}
            continue
        }
        $log="receipts/official-$draw-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
        wsl.exe -e bash limit.sh python -uB validate.py official $member receipts/full --threads 2 --draws $draw *> $log
        $result=$LASTEXITCODE
        Get-Content -LiteralPath $log -Tail 16
        if ($result -ne 0 -or !(Test-Path -LiteralPath $report)) {$failures+=$draw}
    }
    if ($failures.Length -gt 0) {throw "Official draws without complete reports $failures"}
} else {
    $log="receipts/$Mode-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
    wsl.exe -e bash limit.sh python -uB validate.py $Mode $member receipts/full --threads 2 *> $log
    $result=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 16
    if ($result -ne 0) {throw "Engine returned $result"}
}

