# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
param([string]$Python,[switch]$Tally)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTHONPATH="$PSScriptRoot\vendor\scripts;$PSScriptRoot"
$env:TEMP="$PSScriptRoot\tmp"
$env:TMP=$env:TEMP
$env:OPENBLAS_NUM_THREADS='1'
$low=Get-Content 'stack\lowering.json' -Raw | ConvertFrom-Json
$selected=if(Test-Path -LiteralPath 'dqi.kmb'){'dqi.kmb'}else{$low.selected}
$tag=$low.sha256.Substring(0,16)
if(-not (Test-Path -LiteralPath tmp\guard_replay.exe)){
   & $Python -B limit.py rustc.exe --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp\guard_replay.exe guard_replay.rs
   if($LASTEXITCODE){throw 'guard compiler'}
}
if(-not (Test-Path -LiteralPath receipts\counts\model.json)){
   & $Python -B limit.py $Python -uB account.py compile $selected receipts\counts
   if($LASTEXITCODE){throw 'projection'}
}
if(-not (Test-Path -LiteralPath receipts\projected_guards.csv)){
   & $Python -B limit.py $Python -uB project_guards.py
   if($LASTEXITCODE){throw 'guard replay'}
}
if($Tally){
   & $Python -B limit.py $Python -uB tally.py
   if($LASTEXITCODE){throw 'receipt reconciliation'}
} else {
   $engines=0..4 | ForEach-Object {"receipts\$tag\engine-$_.json"}
   & $Python -B limit.py $Python -uB stage_charges.py receipts\counts ([IO.Path]::ChangeExtension($selected,'.resources.json')) "receipts\$tag\engine_stages.csv" @engines
   if($LASTEXITCODE){throw 'engine attribution'}
}
