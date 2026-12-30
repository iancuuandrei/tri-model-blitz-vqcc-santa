# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
Get-Date -Format 'HH:mm:ss'
foreach($dir in Get-ChildItem runs -Directory){
 $p=$dir.FullName
 if(Test-Path "$p\cpu.json"){
  $rec=Get-Content "$p\cpu.json" -Raw | ConvertFrom-Json
  if($rec.rows){Write-Output "$($dir.Name) CPU $($rec.rows[-1].e2_mHa) mHa"}
 }elseif((Test-Path "$p\events.jsonl") -and !(Test-Path "$p\report.json")){
  $ev=Get-Content "$p\events.jsonl" -Tail 1 | ConvertFrom-Json
  Write-Output "$($dir.Name) $($ev.tag) wave $($ev.wave) steps $($ev.steps) fit $($ev.fit_mHa)$($ev.fit) elapsed $($ev.elapsed_s)"
 }
}
Get-ChildItem *.log | Sort-Object LastWriteTime -Descending | Select-Object -First 4 | ForEach-Object {$t=Get-Content $_ -Tail 1; if($t){$_.Name+' '+$t.Substring(0,[math]::Min(116,$t.Length))}}
