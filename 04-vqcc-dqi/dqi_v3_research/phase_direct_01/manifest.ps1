# SPDX-License-Identifier: Apache-2.0
# Freeze the explicit study files and only completed, reproduced reports.
[CmdletBinding()]
param()
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
$here=(Resolve-Path -LiteralPath $PSScriptRoot).Path
if ($here -ne 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\phase_direct_01') {throw 'Use the designated workspace.'}
Push-Location -LiteralPath $here
try {
    $items=@('BRIEF.md','EXTENSION.md','COUNCIL.json','guard.py','limit.py','LICENSE','NOTICE','RESULTS.md','RESULTS.json','replay.ps1','manifest.ps1')
    $items+=Get-ChildItem -LiteralPath chair -File | Where-Object Extension -In '.py','.md','.cpp' | ForEach-Object {"chair/$($_.Name)"}
    $items+=Get-ChildItem -LiteralPath receipts -File -Filter '*.json' | ForEach-Object {"receipts/$($_.Name)"}
    $roster=(Get-Content 'RESULTS.json' -Raw | ConvertFrom-Json).replayed
    foreach($member in $roster.PSObject.Properties.Name) {
        if($member -notmatch '^(max|neon)_[a-z0-9_]+$'){throw $member}
        $items+=@('check.py','REPORT.md','receipt.json','handoff.json')|ForEach-Object {"$member/$_"}
    }
    $records=foreach($item in ($items|Sort-Object -Unique)) {
        $hash=(Get-FileHash -LiteralPath $item -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $item"
    }
    Set-Content -LiteralPath RESEARCH.sha256 -Value $records -Encoding ascii
} finally {
    Pop-Location
}
