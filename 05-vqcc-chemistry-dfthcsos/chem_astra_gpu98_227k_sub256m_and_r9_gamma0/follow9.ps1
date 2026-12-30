# SPDX-License-Identifier: Apache-2.0
# A quick joint fit on the gated R9 probe within the assigned short experiment.
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(12)
while(-not (Test-Path 'runs\R9SHL320\cpu.json')){
 if([DateTime]::UtcNow -gt $end){throw 'R9 ledger incomplete'}
 Start-Sleep -Seconds 5
}
$v=(Get-Content 'runs\R9SHL320\cpu.json' -Raw | ConvertFrom-Json).rows[-1].e2_mHa
if($v -le 21.0){
 & $py -u -B r9post98.py *> R9post.log
 if($LASTEXITCODE -ne 0){Get-Content 'R9post.log' -Tail 8;throw 'R9 post-fit'}
 Get-Content 'R9post.log' -Tail 1
}else{Write-Output "R9 probe completed at $v mHa"}
