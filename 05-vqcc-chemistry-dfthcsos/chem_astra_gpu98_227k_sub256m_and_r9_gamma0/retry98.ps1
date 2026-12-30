# SPDX-License-Identifier: Apache-2.0
param([string]$Source,[string]$Target,[int]$Cycles=6)
. "$PSScriptRoot\env94.ps1"
$parent="extensions\$Source\best.json"
if(-not (Test-Path $parent)){throw 'Missing parent'}
$prev=Get-Content $parent -Raw|ConvertFrom-Json
if($prev.passes){Write-Output 'Already passing';return}
& $py -u -B relax98.py $prev.path $Target $Cycles *> "$Target.log"
if($LASTEXITCODE -ne 0){Get-Content "$Target.log" -Tail 10;throw 'Block relaxation'}
Get-Content "$Target.log" -Tail 1
