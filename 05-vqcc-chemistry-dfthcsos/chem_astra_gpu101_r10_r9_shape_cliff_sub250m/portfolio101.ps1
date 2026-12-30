# SPDX-License-Identifier: Apache-2.0
param([ValidateSet("10","9","41")][string]$Rank,[string[]]$Arms=@('L3','B2','N1','H4'),[switch]$BaseOnly)
. "$PSScriptRoot\job101.ps1"
$base="R${Rank}_0"
if(!(Test-Path "runs\end$Rank\base.cpu.json")){throw 'No passing baseline'}
if(!(Test-Path "arms\$base\result.cpu.json")){Invoke-Job101 "baseline_$Rank" @('batch101.py','baseline',$Rank)}
Invoke-Compile101 $base
if(!(Test-Path "runs\end$Rank\warm_start.json")){Invoke-Job101 "prep_$Rank" @('prep101.py',"end$Rank")}
if($BaseOnly){return}
foreach($design in $Arms){
 Invoke-Follower101 $Rank $design
 foreach($suffix in '','fit','relax'){
  $name="R${Rank}_$design$suffix"
  $p="arms\$name\result.cpu.json"
  if((Test-Path $p) -and (Get-Content $p -Raw|ConvertFrom-Json).passes){Invoke-Compile101 $name}
 }
}
