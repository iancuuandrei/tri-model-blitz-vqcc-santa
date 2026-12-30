# SPDX-License-Identifier: Apache-2.0
param([ValidateSet("primary","track2")][string]$Campaign)
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(36)
while(-not (Test-Path 'runs\SHL1280_early\cpu.json')){
 if([DateTime]::UtcNow -gt $end){throw 'Waited for SHL ledger'}
 Start-Sleep -Seconds 5
}
if($Campaign -eq 'primary'){.\primary98.ps1}
else{.\track2.ps1}
