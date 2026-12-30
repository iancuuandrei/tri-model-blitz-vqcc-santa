# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
$tag='budget_9_127_45'
if(Test-Path "receipts\$tag.summary.json"){return}
$mem=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
if($mem -ne 0){throw 'GPU is occupied'}
$stem="logs\$tag-$(Get-Date -Format yyyyMMddTHHmmss)"
nvidia-smi | Out-File "$stem.before.txt" -Encoding ascii
& $py -u -B budget146.py 9_127_45 --tag $tag --stages 320 --steps 240 --one-rounds 260 --sweeps 29 --fit-iters 390 --resume 1> "$stem.log" 2> "$stem.err"
$rc=$LASTEXITCODE
Start-Sleep -Seconds 2
nvidia-smi | Out-File "$stem.after.txt" -Encoding ascii
nvidia-smi | Out-File logs\final-nvidia-smi.txt -Encoding ascii
if($rc){throw "Worker $tag failed ($rc), inspect $stem.err"}

