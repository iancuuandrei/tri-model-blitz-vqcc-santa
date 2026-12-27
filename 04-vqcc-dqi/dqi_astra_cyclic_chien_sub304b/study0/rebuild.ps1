# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Python,
 [Parameter(Mandatory)][string]$Official,
 [Parameter(Mandatory)][string]$WslPython,
 [string]$CPUs='0,1',
 [switch]$Verify
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='0'
$Official=(Resolve-Path -LiteralPath $Official).Path
$Python=(Resolve-Path -LiteralPath $Python).Path
$env:WSLENV='OFFICIAL/u:PY/u:CPUS/u'
$env:OFFICIAL='/mnt/'+$Official.Substring(0,1).ToLowerInvariant()+$Official.Substring(2).Replace('\','/')
$env:PY=$WslPython
$env:CPUS=$CPUs
function Assert-ReturnCommand([string]$Step){
    if($LASTEXITCODE -ne 0){throw "Failed at $Step, exit code $LASTEXITCODE"}
}
& $Python -B provision.py $Official
Assert-ReturnCommand 'source and two official dependency hashes'
& $Python -uB sat_prove_polarized_gf16_r5.py > receipts\sat_witness.log
Assert-ReturnCommand 'independent SAT and flip-graph search'
& $Python -uB coefficient_replay.py
Assert-ReturnCommand 'exact coefficient reconstruction'
wsl.exe -e bash scope.sh bash -ec '"$PY" -uB test_stream.py'
Assert-ReturnCommand 'phase tests'
wsl.exe -e bash scope.sh bash emit.sh
Assert-ReturnCommand 'raw emission and local reference macros'
& $Python -uB local_lower.py stack
Assert-ReturnCommand 'native terminal and jet postpasses'
& $Python -B audit_calls.py receipts\accounting
Assert-ReturnCommand 'per-stage accounting'
& $Python -B sites.py
Assert-ReturnCommand 'site inventory'
$source=(Get-Content -LiteralPath stack\lowering.json -Raw | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
$expected=(Get-Content -LiteralPath expected.json -Raw | ConvertFrom-Json).sha256
if($actual -ne $expected){throw "Rebuild mismatch $actual. Expected $expected"}
Write-Host "Rebuilt $source SHA-256 $actual"
if($Verify){
    & $Python -uB qualify.py --official $Official --wsl-python $WslPython --threads 2 --cpus $CPUs
    Assert-ReturnCommand 'official and engine draws'
}
