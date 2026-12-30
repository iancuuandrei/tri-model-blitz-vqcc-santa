# SPDX-License-Identifier: Apache-2.0
param([string]$Source,[string]$Target)
. "$PSScriptRoot\env94.ps1"
$branch=Split-Path -Parent $Source
$file=[System.IO.Path]::GetFileNameWithoutExtension($Source)
$dir=Join-Path $branch "fixed_$file"
if(-not (Test-Path $dir)){
 & $py -u -B fixed96.py $Source *> "$($Target)_fixed.log"
 if($LASTEXITCODE -ne 0){throw 'Fixed recovery failed'}
}
$eligible=Get-ChildItem -LiteralPath $dir -Filter 'fixed*.cpu.json' | Where-Object {(Get-Content $_.FullName -Raw|ConvertFrom-Json).passes} | Select-Object -First 1
if($eligible){
 $p=(Get-Content $eligible.FullName -Raw | ConvertFrom-Json).path
 & $py -u -B scale96.py $p "arms/$Target" *> "$($Target)_scale.log"
 if($LASTEXITCODE -ne 0){throw 'Scaling failed'}
 Get-Content "$($Target)_scale.log" -Tail 1
}else{Get-Content "$($Target)_fixed.log" -Tail 1}
