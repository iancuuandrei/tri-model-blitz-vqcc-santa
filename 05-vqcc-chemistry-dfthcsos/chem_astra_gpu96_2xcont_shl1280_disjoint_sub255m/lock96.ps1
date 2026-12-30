# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
function Invoke-LockRun([string]$Label,[string]$Kind,[string]$ParentState){
 if(-not (Test-Path "runs\$Label\report.json")){
   .\gpu95.ps1 $Label lock96.py $Label $Kind $ParentState
 }
 if(-not (Test-Path "runs\$Label\cpu.json")){
   & $py -u -B ledger96.py $Label *> "$Label.cpu.log"
   if($LASTEXITCODE -ne 0){Get-Content "$Label.cpu.log" -Tail 8;throw 'reader'}
   Get-Content "$Label.cpu.log"
 }
}
function Select-LockRun([string]$Phase){
 & $py -u -B ledger96.py choose $Phase
 if($LASTEXITCODE -ne 0){throw 'selection'}
}
foreach($branch in 'k137','k137reset','k137flat','k147flat'){
 if(-not (Test-Path "runs\depth\$branch\cpu.json")){throw 'Stage one incomplete'}
 Invoke-LockRun "probe_$branch" probe "depth/$branch"
}
Select-LockRun probe
$start=(Get-Content probe_selection.json -Raw | ConvertFrom-Json).source
Invoke-LockRun SHL320_deep baseline $start
Invoke-LockRun SHL1280_early early $start
Select-LockRun free
$winner=(Get-Content free_selection.json -Raw | ConvertFrom-Json).winner
Invoke-LockRun relock2 relock $winner
Invoke-LockRun focus focus relock2
Select-LockRun end

