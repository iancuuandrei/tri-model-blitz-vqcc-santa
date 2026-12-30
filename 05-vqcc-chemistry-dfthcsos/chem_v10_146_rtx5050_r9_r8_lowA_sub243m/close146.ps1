# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
if(-not (Get-Content 'logs\campaign.log' -Tail 1).StartsWith('campaign end')){throw 'Training has not finished'}
if((Get-Item 'logs\campaign.err').Length -gt 0){throw 'Review campaign errors first'}
$usage=nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits -i 0
if([int]$usage.Split(',')[0] -ne 0){throw "Device still in use $usage"}
nvidia-smi | Set-Content -Encoding utf8 -LiteralPath 'logs\final-nvidia-smi.txt'
& $py -u -B report146.py
if($LASTEXITCODE -ne 0){throw 'Report failed'}
& $py -u -B -c "from report146 import *; rows=Path('SHA256SUMS.txt').read_text().splitlines(); assert all(sha(k)==v for v,k in (r.split('  ',1) for r in rows)); print(len(rows),'hashes confirmed',peak_rss())"
if($LASTEXITCODE -ne 0){throw 'Manifest verification failed'}
Get-FileHash RESULTS.md,results.json,SHA256SUMS.txt | Format-List Path,Hash
Get-Content logs\final-nvidia-smi.txt
