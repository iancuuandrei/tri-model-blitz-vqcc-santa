# SPDX-License-Identifier: Apache-2.0
# Start after the R10 sequence. One CPU lane is reserved for the R10 follower run.
. "$PSScriptRoot\env94.ps1"
$limit=(Get-Date).AddMinutes(60)
while(!(Test-Path runs\end10\report.json)){
 if((Get-Date) -gt $limit){throw "R10 endgame not ready"}
 Start-Sleep -Seconds 6
}
if((Get-Content runs\plus10\k167\cpu.json -Raw|ConvertFrom-Json).e_c_mHa -le 11.45){
 .\cut101.ps1 41 'plus10/k167'
}
if(!(Test-Path 'runs\depth9\report.json')){.\gpu95.ps1 depth9 depth101.py depth9 start9 75000}
.\tracks101.ps1 9
if(Test-Path runs\end9\base.cpu.json){
 $e2=(Get-Content runs\end9\base.cpu.json -Raw|ConvertFrom-Json).official.error_2
 if($e2 -le 0.0188){.\cut101.ps1 45 'depth9/k212'}
}
