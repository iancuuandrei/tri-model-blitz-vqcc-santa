# SPDX-License-Identifier: Apache-2.0
# Astra 98. Invoke only after previous trainer exited and the device is idle.
param([ValidateSet("probe","shl","r9","r9lock","other")][string]$Phase)
. "$PSScriptRoot\env94.ps1"
function Invoke-Wave98([string]$Name,[string]$Kind,[string]$Source){
 if (-not (Test-Path "runs\$Source\cpu.json")){throw 'Parent not yet read on CPU'}
 if (-not (Test-Path "runs\$Name\report.json")){.\gpu95.ps1 $Name lock98.py $Name $Kind $Source}
 if (-not (Test-Path "runs\$Name\cpu.json")){
   & $py -u -B ledger98.py $Name *> "$Name.cpu.log"
   if($LASTEXITCODE -ne 0){Get-Content "$Name.cpu.log" -Tail 10;throw 'lock CPU readback'}
   Get-Content "$Name.cpu.log"
 }
}
if($Phase -eq "probe"){
 foreach ($suffix in 'k227','k227reset'){Invoke-Wave98 "probe_$suffix" probe "depth/$suffix"}
 & $py -u -B ledger98.py choose probe
 if($LASTEXITCODE -ne 0){throw 'probe selection'}
}
if($Phase -in 'shl','other'){
 $source=(Get-Content probe_selection.json -Raw | ConvertFrom-Json).source
 if($Phase -eq 'shl'){Invoke-Wave98 SHL1280_early early $source}
 else{
    $other=if($source -eq 'depth/k227'){'depth/k227reset'}else{'depth/k227'}
    Invoke-Wave98 SHL1280_other early $other
 }
}
if($Phase -eq "r9"){.\gpu95.ps1 depth9 depth98.py depth9 9}
if($Phase -eq "r9lock"){
 $e=(Get-Content runs\depth9\k137\cpu.json -Raw | ConvertFrom-Json).e_c_mHa
 if($e -le 13.0){Invoke-Wave98 R9SHL320 baseline depth9/k137}
 else {Write-Output "Closed at $e mHa"}
}
