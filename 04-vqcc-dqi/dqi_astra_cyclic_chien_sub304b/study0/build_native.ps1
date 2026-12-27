# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory)][string]$Python, [Parameter(Mandatory)][string]$Km, [Parameter(Mandatory)][string]$Data)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH="$Km;$PSScriptRoot\vendor\scripts;$PSScriptRoot"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONHASHSEED='0'
& $Python -B provision.py $Data
if ($LASTEXITCODE) {throw 'provision'}
& $Python -uB sat_prove_polarized_gf16_r5.py > receipts\sat_witness.log
if ($LASTEXITCODE) {throw 'SAT and flip-graph witnesses'}
& $Python -uB coefficient_replay.py
if ($LASTEXITCODE) {throw 'coefficient replay'}
& $Python -uB test_stream.py
if ($LASTEXITCODE) {throw 'phase controls'}
& $Python -uB jet_macros.py
if ($LASTEXITCODE) {throw 'jet macros'}
& $Python -uB stack\code\component.py --src "$PSScriptRoot\stack\conf_build" --official $Data --out "$PSScriptRoot\stack" fullnp
if ($LASTEXITCODE) {throw 'raw generator'}
& $Python -uB local_lower.py stack
if ($LASTEXITCODE) {throw 'local lowering'}
& $Python -B audit_calls.py receipts\accounting
if ($LASTEXITCODE) {throw 'accounting'}
& $Python -B sites.py
if ($LASTEXITCODE) {throw 'site inventory'}
$member=(Get-Content stack\lowering.json -Raw | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
$expected=(Get-Content expected.json -Raw | ConvertFrom-Json).sha256
if($actual -ne $expected){throw "Rebuild mismatch $actual. Expected $expected"}
Write-Host "Rebuilt $member SHA-256 $actual"
