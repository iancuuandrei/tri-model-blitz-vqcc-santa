# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(25)
while(-not ((Test-Path 'runs\R9SHL320\cpu.json') -and (Test-Path 'arms\PH1reorderfit\lambda\summary.json'))){
 if([DateTime]::UtcNow -gt $end){throw 'Check R9 ledger and previous comparison'}
 Start-Sleep -Seconds 10
}
& $py -u -B waves98.py extra 1 H1allordered/H1/6/1/39/imp8,quad7 H4full/H4full/5/1/24/imp8,quad6,short
if($LASTEXITCODE -ne 0){throw 'Additional search'}
& $py -u -B single98.py H4full *> extra_H4full.log
if($LASTEXITCODE -ne 0){throw 'Additional fixed H4 trial'}
