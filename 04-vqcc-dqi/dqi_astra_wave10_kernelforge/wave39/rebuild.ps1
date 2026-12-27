# SPDX-License-Identifier: Apache-2.0
param(
  [Parameter(Mandatory)][string]$Python, [Parameter(Mandatory)][string]$Km,
  [Parameter(Mandatory)][string]$Data, [switch]$Screen, [switch]$Official,
  [string]$WslPython, [string]$CPUs='0,1'
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path -LiteralPath $Python).Path
$Km=(Resolve-Path -LiteralPath $Km).Path
$Data=(Resolve-Path -LiteralPath $Data).Path
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH="$Km;$PSScriptRoot\vendor\scripts;$PSScriptRoot"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONHASHSEED='0'
$env:OFFICIAL=$Data
$env:TEMP="$PSScriptRoot\tmp"
$env:TMP=$env:TEMP
foreach($name in 'tmp','receipts'){New-Item -ItemType Directory -Force -Path $name | Out-Null}
if(Test-Path -LiteralPath 'stack\full.kmb'){throw 'Use a fresh extraction for a source build'}
function Invoke-NativeDQI([string[]]$Params){
  Write-Host "$(Get-Date -Format o) $($Params[0])"
  & $Python -B limit.py $Python -uB @Params
  if($LASTEXITCODE){throw "failed $($Params[0]), exit $LASTEXITCODE"}
}
Invoke-NativeDQI @('inputs.py')
Invoke-NativeDQI @('service_bound.py')
Invoke-NativeDQI @('check_polynomials.py')
Invoke-NativeDQI @('provision.py',$Data)
Invoke-NativeDQI @('sat_prove_polarized_gf16_r5.py')
Invoke-NativeDQI @('coefficient_replay.py')
Invoke-NativeDQI @('test_pair67.py')
Invoke-NativeDQI @('test_stream.py')
Invoke-NativeDQI @('test17.py')
Invoke-NativeDQI @('test_hoist5.py')
Invoke-NativeDQI @('half_search.py')
Invoke-NativeDQI @('layout_cut.py')
if(Test-Path -LiteralPath 'trace_scan.py'){
  Invoke-NativeDQI @('trace_plan.py')
  Invoke-NativeDQI @('test_trace_scan.py')
}
Invoke-NativeDQI @('jet_macros.py')
Invoke-NativeDQI @('stack\code\component.py','--src',"$PSScriptRoot\stack\conf_build",'--official',$Data,'--out',"$PSScriptRoot\stack",'fullnp')
Invoke-NativeDQI @('local_lower.py','stack')
Invoke-NativeDQI @('audit_calls.py','receipts\accounting')
Invoke-NativeDQI @('sites.py')
$member=(Get-Content 'stack\lowering.json' -Raw | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
$expected=(Get-Content -LiteralPath 'expected.json' -Raw | ConvertFrom-Json).sha256
if($actual -ne $expected){throw "Rebuild mismatch $actual. Expected $expected"}
Copy-Item -LiteralPath $member -Destination 'dqi.kmb'
Copy-Item -LiteralPath ([IO.Path]::ChangeExtension($member,'.resources.json')) -Destination 'dqi.resources.json'
Write-Host "Verified dqi.kmb SHA-256 $actual"
if($Screen){
    & $Python -B limit.py g++.exe -std=c++20 -O3 -march=native -static -o tmp\kmbsim.exe kmbsim.cpp
    if($LASTEXITCODE){throw 'kmbsim compilation'}
    & .\screen.ps1 -Python $Python -Km $Km -Data $Data -Sim "$PSScriptRoot\tmp\kmbsim.exe"
}
if($Official){
    if(-not $WslPython){throw 'Set -WslPython to the WSL executable in the competition environment'}
    Invoke-NativeDQI @('qualify.py','--official',$Data,'--wsl-python',$WslPython,'--threads','2','--cpus',$CPUs,'--action','official')
}
if($Screen -and $Official){& .\breakdown.ps1 -Python $Python -Tally}
