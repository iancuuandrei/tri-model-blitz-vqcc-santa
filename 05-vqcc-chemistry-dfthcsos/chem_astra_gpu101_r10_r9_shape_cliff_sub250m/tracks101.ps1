# SPDX-License-Identifier: Apache-2.0
param([ValidateSet("10","9")][string]$Rank,[switch]$WaitDepth)
. "$PSScriptRoot\env94.ps1"
function Invoke-Reader101([string]$LogName,[string[]]$Arguments){
 & $py -u -B @Arguments *> $LogName
 if($LASTEXITCODE -ne 0){Get-Content $LogName -Tail 10;throw $LogName}
 Get-Content $LogName -Tail 3
}
function Invoke-Continuous101([string]$Run,[string]$Source,[int]$Steps){
 if(!(Test-Path "runs\$Run\report.json")){.\gpu95.ps1 $Run depth101.py $Run $Source $Steps}
 Invoke-Reader101 "$Run.read.log" @('checkpoint101.py',$Run,[string][math]::Ceiling($Steps/15000))
}
function Invoke-Lock101([string]$Run,[string]$Mode,[string]$Source){
 if(!(Test-Path "runs\$Run\report.json")){.\gpu95.ps1 $Run lock101.py $Run $Mode $Source}
 if(!(Test-Path "runs\$Run\cpu.json")){Invoke-Reader101 "$Run.cpu.log" @('ledger101.py',$Run)}
}
function Invoke-Probes101([string]$Endpoint,[string]$Tag,[string[]]$Trees){
 if(!(Test-Path "runs\${Tag}_refined\run.json")){Invoke-Reader101 "$Tag.tree.log" @('tree101.py',$Endpoint,$Tag)}
 foreach($tree in $Trees){Invoke-Lock101 "probe${Rank}_${Tag}_$tree" 'probe' "${Tag}_$tree"}
}
# One trial may occupy the second CPU lane while depth9 runs on GPU.
# Let it close its job receipt before starting this lane's checkpoint reader.
if($Rank -eq '9' -and (Test-Path 'trial_R10_N1.log') -and !(Test-Path 'trial_R10_N1.job.json')){
 $until=(Get-Date).AddMinutes(20)
 while(!(Test-Path 'trial_R10_N1.job.json')){
  if((Get-Date) -gt $until){throw 'N1 worker has no completion receipt'}
  Start-Sleep -Seconds 4
 }
}
if($WaitDepth){
 $last=if($Rank -eq '10'){'k137'}else{'k212'}
 $limit=(Get-Date).AddMinutes(22)
 while(!(Test-Path "runs\depth$Rank\$last\cpu.json") -or !(Test-Path "runs\depth$Rank\report.json")){
    if((Get-Date) -gt $limit){throw "Continuous checkpoint timeout"}
    Start-Sleep -Seconds 4
 }
 Start-Sleep -Seconds 3
}else{
 Invoke-Continuous101 "depth$Rank" "start$Rank" 75000
}
if($Rank -eq '10'){
 $lastDelta=(Get-Content runs\depth10\k122\cpu.json -Raw|ConvertFrom-Json).e_c_mHa-(Get-Content runs\depth10\k137\cpu.json -Raw|ConvertFrom-Json).e_c_mHa
 if($lastDelta -gt .06){Invoke-Continuous101 'plus10' 'depth10/k137' 30000}
 Invoke-Probes101 'depth10/k137' 'T137' @('archived','refined','native')
 if($lastDelta -gt .06){Invoke-Probes101 'plus10/k167' 'T167' @('archived','refined','native')}
}else{
 Invoke-Probes101 'depth9/k212' 'T212' @('native','refined')
}
Invoke-Reader101 "selection$Rank.log" @('choose101.py',$Rank)
$choice=Get-Content "selection$Rank.json" -Raw | ConvertFrom-Json
if($choice.launch){
 Invoke-Lock101 "shl$Rank" 'early' $choice.winner
 if(!(Test-Path "runs\end$Rank\report.json")){Invoke-Reader101 "end$Rank.log" @('endgame96.py',"shl$Rank","end$Rank")}
}

