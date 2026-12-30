# SPDX-License-Identifier: Apache-2.0
Set-Location $PSScriptRoot
while(!(Test-Path -LiteralPath 'stop.monitor')){
$used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
"$(Get-Date -Format o),$used" | Add-Content -LiteralPath 'logs\device.csv'
if($used -gt 2380){New-Item -ItemType File -Path forge\halt -Force|Out-Null}
Start-Sleep -Seconds 4
}
