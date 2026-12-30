# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
function Invoke-Job101([string]$LogName,[string[]]$Arguments){
 $log="$LogName.log"
 $processStart=(Get-Date).ToUniversalTime().ToString('o')
 & $py -u -B @Arguments *> $log
 $code=$LASTEXITCODE
 $event=[ordered]@{start=$processStart;end=(Get-Date).ToUniversalTime().ToString('o');args=$Arguments;exit_code=$code}
 $event | ConvertTo-Json -Compress | Set-Content -Encoding utf8 "$LogName.job.json"
 Get-Content $log -Tail 1
 if($code){Get-Content $log -Tail 12;throw $LogName}
}
function Invoke-Compile101([string]$Arm){
 if(!(Test-Path "arms\$Arm\proof.json")){Invoke-Job101 "compile_$Arm" @('batch101.py',$Arm)}
}
function Invoke-Follower101([string]$Rank,[string]$Design,[string]$Suffix='',[string]$Options='imp8,quad7'){
 $name="R${Rank}_$Design$Suffix"
 $path="arms\$name"
 if(!(Test-Path "$path\report.json")){Invoke-Job101 "trial_$name" @('trial101.py',"end$Rank",$name,$Design,'6','1','39',$Options)}
 $first=Get-Content "$path\result.cpu.json" -Raw | ConvertFrom-Json
 if($first.passes){Write-Output "Pass $name";return}
 $fit=$name+'fit'
 if(!(Test-Path "extensions\$fit\best.json")){Invoke-Job101 "fit_$name" @('jointfit96.py',"$path\coupled0.npz",$fit,'6')}
 $best=Get-Content "extensions\$fit\best.json" -Raw | ConvertFrom-Json
 if($best.passes){Write-Output "Pass $fit";return}
 $relax=$name+'relax'
 if(!(Test-Path "extensions\$relax\best.json")){Invoke-Job101 "relax_$name" @('relax98.py',$best.path,$relax,'5')}
 $last=Get-Content "extensions\$relax\best.json" -Raw | ConvertFrom-Json
 Write-Output "Relaxed $relax $($last.passes) $($last.official.error_1) $($last.official.error_2)"
}
