# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
$mem=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if($mem -ne 0){throw 'GPU is occupied'}
$stem="logs\control12-$(Get-Date -Format yyyyMMddTHHmmss)"
nvidia-smi | Out-File "$stem.before.txt" -Encoding ascii
& $py -u -B gentle_live164.py 1> "$stem.log" 2> "$stem.err"
$rc=$LASTEXITCODE
Start-Sleep -Seconds 2
nvidia-smi | Out-File "$stem.after.txt" -Encoding ascii
nvidia-smi | Out-File logs\final-nvidia-smi.txt -Encoding ascii
if($rc){throw "Control failed ($rc), inspect $stem.err"}
