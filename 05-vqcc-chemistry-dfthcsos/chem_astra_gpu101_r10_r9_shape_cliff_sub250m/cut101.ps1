# SPDX-License-Identifier: Apache-2.0
param([int]$C,[string]$Source)
. "$PSScriptRoot\env94.ps1"
if(!(Test-Path "runs\cut$C\cpu.json")){
 & $py -u -B prune101.py $Source $C *> "cut$C.log"
 if($LASTEXITCODE){throw "Pruning error"}
}
if(!(Test-Path "runs\prune$C\report.json")){.\gpu95.ps1 "prune$C" depth101.py "prune$C" "cut$C" 20000}
& $py -u -B checkpoint101.py "prune$C" 2 *> "prune$C.cpu.log"
if($LASTEXITCODE){throw "Readback error"}
Get-Content "prune$C.cpu.log"
