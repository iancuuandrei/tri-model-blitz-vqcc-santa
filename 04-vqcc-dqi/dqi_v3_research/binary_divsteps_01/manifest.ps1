# SPDX-License-Identifier: Apache-2.0
# Freeze the explicit study files and only completed, reproduced reports.
[CmdletBinding()]
param()
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
$here=(Resolve-Path -LiteralPath $PSScriptRoot).Path
if ($here -ne 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\binary_divsteps_01') {throw 'Use the designated workspace.'}
Push-Location -LiteralPath $here
try {
    $items=@('BRIEF.md','COUNCIL.json','FOLLOWUP.json','guard.py','limit.py','LICENSE','NOTICE','RESULTS.md','RESULTS.json','replay.ps1','manifest.ps1')
    $items+=@('source36b.zip','source36c.zip')
    if(Test-Path RECONCILE.json){$items+='RECONCILE.json'}
    foreach($d in @('candidate','cmain')) {
        foreach($file in @('officialpaged.log','receipts/cache11/certified.json','receipts/cacheResume/certified.json')) {
            if((Test-Path "$d/$file") -and ($file -ne 'officialpaged.log' -or (Test-Path 'RECONCILE.json'))){$items+="$d/$file"}
        }
    }
    if(Test-Path QUALIFICATION_C.json){$items+='QUALIFICATION_C.json'}
    $items+=Get-ChildItem -LiteralPath tmp -File -Filter 'diagnose-008850d0c956-engine-*.json' | ForEach-Object {"tmp/$($_.Name)"}
    $items+=Get-ChildItem -LiteralPath tmp -File -Filter 'diagnose-e1dee6e5f471-engine-*.json' | ForEach-Object {"tmp/$($_.Name)"}
    foreach($d in @('candidate','rebuild','cmain','crepro')) {
        foreach($file in @('dqi.resources.json','receipts/resources55.json','stack/ordered36.json','receipts/accounting/stage_pairs.csv')){
            if(Test-Path "$d/$file"){$items+="$d/$file"}
        }
        foreach($h in Get-ChildItem -LiteralPath "$d/receipts" -File -Recurse -Filter '*.json') {
            if ($h.Directory.Name -match '^[a-f0-9]{16}$' -or $h.Name -match '^(replay-|regressions36)') { $items+=([IO.Path]::GetRelativePath($here,$h.FullName)).Replace('\','/') }
        }
    }
    if(Test-Path QUALIFICATION.json){$items+='QUALIFICATION.json'}
    $items+=Get-ChildItem -LiteralPath chair -File | Where-Object Extension -In '.py','.md','.cpp','.sh' | ForEach-Object {"chair/$($_.Name)"}
    $items+=Get-ChildItem -LiteralPath receipts -File -Filter '*.json' | ForEach-Object {"receipts/$($_.Name)"}
    $roster=(Get-Content 'RESULTS.json' -Raw | ConvertFrom-Json).replayed
    foreach($member in $roster.PSObject.Properties.Name) {
        if($member -notmatch '^(max|neon)_[a-z0-9_]+$'){throw $member}
        $items+=Get-ChildItem -LiteralPath $member -File -Filter '*.cpp' | ForEach-Object {"$member/$($_.Name)"}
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
