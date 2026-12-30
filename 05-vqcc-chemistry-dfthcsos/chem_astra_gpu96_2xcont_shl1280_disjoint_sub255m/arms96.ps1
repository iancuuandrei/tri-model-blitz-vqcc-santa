# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
if(-not (Test-Path 'runs\endgame\report.json')){throw 'Stage two base is missing'}
if([int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) -ne 0){throw 'GPU not clear'}
$jobs=@(
 'B1mixs/6/2/18/full','A1mixr/5/1/15/full','A1soft/6/2/16/full','A0/7/2/16/full','B1/6/2/18/full','A1/6/2/19/full',
 'B2/5/1/14/full','B3/5/2/12/full','A3/5/1/13/full','A2/6/1/13/full','B1plus/5/2/16/full','B2four/4/1/10/short',
 'A2mix/4/1/9/short','B3mixs/5/2/14/full','A2nine/5/1/15/full','A3wide/3/1/7/short','B3four/4/2/9/short','B1s/6/2/17/full','B1six/5/1/13/full')
& $py -u -B queue96.py fit arms endgame 6 @jobs
if ($LASTEXITCODE -ne 0){throw 'Check per-arm logs.'}

