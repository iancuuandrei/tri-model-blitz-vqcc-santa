# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(11)
while(-not ((Test-Path 'runs\depth\report.json') -and (Test-Path 'runs\depth\k227reset\cpu.json') -and (Test-Path 'gpu_final.csv'))){
 if ([DateTime]::UtcNow -gt $end){throw 'Depth or CPU reader incomplete'}
 Start-Sleep -Seconds 3
}
.\gpu98.ps1 probe
.\gpu98.ps1 shl
