# SPDX-License-Identifier: Apache-2.0
param([string]$tag,[string]$todo)
. "$PSScriptRoot\env.ps1"
$env:LOCALAPPDATA=$env:APPDATA=$env:USERPROFILE=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES='0'
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv | Tee-Object -FilePath "receipts\before_$tag.csv"
if([int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -ne 0){throw "Busy"}
& $py -u -B main147.py @($todo.Split(' ')) 1> "logs\$tag.log" 2> "logs\$tag.err"
$rc=$LASTEXITCODE
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv | Tee-Object -FilePath "receipts\after_$tag.csv"
Get-Content "logs\$tag.err" -Tail 18
exit $rc
