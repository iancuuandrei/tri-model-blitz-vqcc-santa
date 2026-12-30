# SPDX-License-Identifier: Apache-2.0
param([switch]$Fresh)
. "$PSScriptRoot\env.ps1"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:COUPLED_GPU='0'
if($Fresh -and (Test-Path raw_replay.json)){
    Move-Item -LiteralPath 'raw_replay.json' -Destination ("runs\raw_prev_{0}.json" -f [DateTimeOffset]::UtcNow.ToUnixTimeSeconds())
}
foreach($name in 'continuous.py','replay.py','handoff.py','report123.py'){
    & $py -B -u $name
    if($LASTEXITCODE){throw "Replay failed in $name"}
}
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected,$file=$_ -split '  ',2
    if((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected){throw "Hash mismatch on $file"}
}
