# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
Get-Date -Format 'HH:mm:ss'
foreach($label in 'depth9','R9SHL320'){
 if(Test-Path "$label.log"){
  $row=(Get-Content "$label.log" -Tail 1) -replace '^[^ ]+ ',''
  if($row.StartsWith('{')){$v=$row|ConvertFrom-Json;Write-Output "$label $($v.tag) steps=$($v.steps) wave=$($v.wave) peak=$($v.peak_sample_MiB)"}
 }
}
Get-ChildItem 'runs\depth9\k*\cpu.json' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | ForEach-Object {$v=Get-Content $_ -Raw | ConvertFrom-Json;Write-Output "$($v.steps) $($v.e_c_mHa)"}
foreach($file in 'arm_H*.log','newfit_*.log','midfit_*.log','latefit_*.log','P*98again.log'){
 Get-ChildItem $file -ErrorAction SilentlyContinue | ForEach-Object {
  $line=Get-Content $_ -Tail 1
  if ($line -and ($line -notmatch 'FINISH|selected |fit False|steady False|deep False')){
     $_.BaseName+' '+$line.Substring(0,[Math]::Min(91,$line.Length))
  }
 }
}
foreach($file in 'PR1_sharpen.log','PH1reorderfit_tuned.log','deeper_PH2lite_fit.log','r9_live.log','primary.log','track2.log'){
 if(Test-Path $file){$line=Get-Content $file -Tail 1;if($line){$file+' '+$line.Substring(0,[Math]::Min(86,$line.Length))}}
}

