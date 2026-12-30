# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
$warmId=[int](Get-Content 'logs\warm.pid')
if(Get-Process -Id $warmId -ErrorAction SilentlyContinue){Wait-Process -Id $warmId}
if(-not (Test-Path 'receipts\9_127_48.continuous.json')){throw 'warm job incomplete'}
& $py -u -B campaign146.py
exit $LASTEXITCODE
