# SPDX-License-Identifier: Apache-2.0
param([int]$Scale=6)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:TMP=$env:TEMP=(Join-Path $PWD 'tmp')
$singles=@(Get-ChildItem 'kernels/seeds' -Filter '*.dat' | Where-Object { !$_.Name.StartsWith('wr') } | Sort-Object Name | ForEach-Object {"kernels/seeds/$($_.Name)"})
$coupled=@('kernels/seeds/wr0.dat','kernels/seeds/wr1.dat','kernels/seeds/wr2.dat')
$path='receipts/graph.csv'
"mode seedfile seed initial best moves flips plus merges restarts audits mixed_terms_inserted visits_at_best lateral" | Set-Content $path -Encoding utf8NoBOM
foreach($mode in @('ext','bil')){
    & .\tmp\flip.exe $mode (18000000*$Scale) 164298 $coupled | Add-Content $path
    if($LASTEXITCODE){throw 'Pair tensor audit failed'}
    & .\tmp\flip.exe $mode (900000*$Scale) 1234997 $singles | Add-Content $path
    if($LASTEXITCODE){throw 'Multiplication tensor audit failed'}
}
Get-Content $path -Tail 4
$extra=@(Get-ChildItem 'kernels/extra' -Filter '*.dat' | Sort-Object Name | ForEach-Object {"kernels/extra/$($_.Name)"})
Get-Content $path -First 1 | Set-Content receipts/graph-extra.csv -Encoding utf8NoBOM
foreach($mode in @('ext','bil')){
    & .\tmp\flip.exe $mode (4000000*$Scale) 2094830 $extra | Add-Content receipts/graph-extra.csv
    if($LASTEXITCODE){throw 'extra tensor audit'}
}
