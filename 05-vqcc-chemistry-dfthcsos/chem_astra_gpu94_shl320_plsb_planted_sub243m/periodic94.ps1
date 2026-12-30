# SPDX-License-Identifier: Apache-2.0
param([string]$Label,[int]$Depth,[string]$Rank,[int]$Plant,[int]$Seed=2041,[string]$Scale="1")
. "$PSScriptRoot\env94.ps1"
$env:CUDA_VISIBLE_DEVICES='0'
try {
 if(Test-Path -LiteralPath "runs\$Label"){throw "Run already exists"}
 & $py -u -B periodic94.py $Label $Depth $Rank $Plant $Seed $Scale *> "$Label.log"
 if ($LASTEXITCODE -ne 0){Get-Content "$Label.log" -Tail 16;throw "Trainer failed"}
 Get-Content "$Label.log" -Tail 2
} finally {
 $env:CUDA_VISIBLE_DEVICES='-1'
 $mem=nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
 if ([int]$mem -ne 0){Start-Sleep -Seconds 3}
 nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_final.csv
 Get-Content gpu_final.csv
 if ([int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -ne 0){throw "GPU not empty"}
}


