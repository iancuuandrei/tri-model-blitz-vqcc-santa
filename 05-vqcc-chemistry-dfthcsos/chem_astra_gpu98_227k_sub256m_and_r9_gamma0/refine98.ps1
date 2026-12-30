# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(12)
while(-not (Test-Path 'extensions\PH1mixfit\best.json')){
 if([DateTime]::UtcNow -gt $end){throw 'No finished extension'}
 Start-Sleep -Seconds 4
}
& $py -u -B continue98.py bridge 2 PH1mix/steady/best/8 PH1soft/steady/coupled0/7 PH1/steady/best/7
if($LASTEXITCODE -ne 0){throw 'Check per-arm logs.'}
