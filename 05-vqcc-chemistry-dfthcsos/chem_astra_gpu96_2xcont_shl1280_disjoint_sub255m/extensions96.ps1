# SPDX-License-Identifier: Apache-2.0
# Execute from a fresh reproduction after the original and same-grid repeats.
. "$PSScriptRoot\env94.ps1"
function Invoke-Fit96([string]$Tool, [string[]]$Arguments){
 & $py -u -B $Tool @Arguments
 if ($LASTEXITCODE -ne 0){throw "Failed $Tool $Arguments"}
}
Invoke-Fit96 queue96.py @('fit','arms','endgame','3','B2grade/5/1/27/full','B2extra/5/1/25/full','B2tight/6/2/30/full')
Invoke-Fit96 joint96.py @('arms/B3mixs/surface2.npz','B3joint')
$items=@(
 'B1w/coupled0/B1fit/3','A1w/fresh0/A1fit/3','B1plus/coupled0/B1plusfit/4','B3mixs/surface2/B3fit/5',
 'A2nine/coupled0/A2ninefit/4','B2w/coupled0/B2fit/4','B1six/coupled0/B1sixfit/6','A2w/coupled0/A2fit/6',
 'B2tight/coupled0/B2tightfit/4','B2grade/coupled0/B2gradefit/4','B2extra/coupled0/B2extrafit/4','A3w/coupled0/A3wfit/4')
foreach($item in $items){
 $arm,$point,$name,$count=$item.Split('/')
 Invoke-Fit96 jointfit96.py @("arms/$arm/$point.npz",$name,$count)
}
foreach($arm in 'B1six','B2four','B2w','B3w','A2w'){
 Invoke-Fit96 deep96.py @($arm,($arm+'deep'))
}
Invoke-Fit96 fixed96.py @('extensions/B2fit/step3.npz')
$pick=Get-ChildItem 'extensions/B2fit/fixed_step3' -Filter 'fixed*.cpu.json' | Where-Object {(Get-Content $_.FullName -Raw|ConvertFrom-Json).passes} | Select-Object -First 1
if($pick){
 $source=(Get-Content $pick.FullName -Raw|ConvertFrom-Json).path
 Invoke-Fit96 scale96.py @($source,'arms/B2close')
}
foreach($a in 'A0w','B1mixsw','B1fit','A1fit','B3fit','B1plusfit','A2ninefit','B3joint','B2close','B2wdeep','B1sixdeep','B1sixfit','A2fit','A2wdeep'){
 if(Test-Path "arms/$a/report.json"){Invoke-Fit96 lambda96.py @("arms/$a/result.npz")}
}
foreach($profile in 'fast','tuned','strong'){
 $names=switch($profile){
  'fast' { 'A1fit','B3fit','B3joint','B1sixdeep','B1sixfit' }
  'tuned' { 'A2ninefit','B1fit','B1plusfit','B2close','A2fit','B2wdeep','A2wdeep' }
  'strong' { 'A1softw','B2close','B2wdeep' }
 }
 $eligible=@($names | Where-Object {Test-Path "arms/$_/result.cpu.json"})
 if($eligible.Count -gt 0){Invoke-Fit96 queue96.py (@('proof','arms',$profile,'3')+$eligible)}
}
foreach($a in Get-ChildItem 'arms' -Directory){
 $p=Join-Path $a.FullName 'result.cpu.json'
 if((Test-Path $p) -and (Get-Content $p -Raw|ConvertFrom-Json).passes -and -not (Test-Path (Join-Path $a.FullName 'proof.json'))){
   Invoke-Fit96 queue96.py @('proof','arms','fast','3',$a.Name)
 }
}

