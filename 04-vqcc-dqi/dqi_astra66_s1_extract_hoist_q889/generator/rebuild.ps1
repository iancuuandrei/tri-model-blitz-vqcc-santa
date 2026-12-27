# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Data,
 [Parameter(Mandatory)][string]$WslPython,
 [string]$Python='python.exe',
 [string]$CPUs='0,1',
 [ValidateSet('Clean','Full')][string]$Variant,
 [switch]$Verify
)
$ErrorActionPreference='Stop'
$Data=(Resolve-Path -LiteralPath $Data).Path
$Python=(Get-Command $Python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path tmp,receipts | Out-Null
if((Test-Path -LiteralPath 'stack\full.kmb') -or (Test-Path -LiteralPath 'dqi.kmb')){throw 'Use a fresh extraction.'}
$env:TMP=$env:TEMP=$env:TMPDIR=Join-Path $PSScriptRoot 'tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:DQI_BASE='0'
$env:MODE_SCAN='1'
$env:DQI_TRACE='1'
$env:WIDTH='889'
$variants=Get-Content -LiteralPath 'expected.json' -Raw | ConvertFrom-Json
if (-not $Variant) { $Variant=$variants.selected }
$env:SCAN55=$Variant
# S1 #66, 2026-12-27. expected.json records the #55 parent only.
$parent=$variants.variants.$Variant
Write-Host "Building S1 #66 over $Variant"
function Invoke-SourceStep([string[]]$Params){
    & $Python -B limit.py $Python -uB @Params
    if($LASTEXITCODE){throw "Error at $($Params[0]), exit code $LASTEXITCODE"}
}
Invoke-SourceStep @('inputs.py')
Invoke-SourceStep @('check_polynomials.py')
Invoke-SourceStep @('provision.py',$Data)
Invoke-SourceStep @('sat_prove_polarized_gf16_r5.py')
Invoke-SourceStep @('coefficient_replay.py')
$env:WSLENV='OFFICIAL/u:PY/u:CPUS/u:WIDTH/u:DQI_TRACE/u:DQI_BASE/u:MODE_SCAN/u:PYTHONHASHSEED/u:SCAN55/u'
$env:OFFICIAL='/mnt/'+$Data.Substring(0,1).ToLowerInvariant()+$Data.Substring(2).Replace('\','/')
$env:PY=$WslPython
$env:CPUS=$CPUs
wsl.exe -e bash scope.sh bash -ec '"$PY" -uB tests55.py; bash emit.sh'
if($LASTEXITCODE){throw 'WSL unit checks or emission failed.'}
Invoke-SourceStep @('local_lower.py','stack')
& $Python -B limit.py rustc --edition=2021 -O -C codegen-units=1 -o tmp\cache.exe cache11.rs
if($LASTEXITCODE){throw 'cache compiler'}
Invoke-SourceStep @('cache11.py')
Invoke-SourceStep @('audit_calls.py','receipts\accounting')
Invoke-SourceStep @('sites.py')
$member=(Get-Content 'stack\lowering.json' -Raw | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
Invoke-SourceStep @('resources55.py',$Variant)
$resources=[IO.Path]::ChangeExtension($member,'.resources.json')
$info=Get-Content -LiteralPath $resources -Raw | ConvertFrom-Json
# This first build must reconcile to its fresh resource audit. Do not label
# the parent digest as the expected output for a different circuit.
$audit=Get-Content -LiteralPath 'receipts/resources55.json' -Raw | ConvertFrom-Json
if($actual -eq $parent.sha256 -or $actual -ne $audit.sha256 -or $info.sha256 -ne $actual -or $info.Q -ne 889 -or $info.num_bits -ne $audit.num_bits -or $info.Z_POW -ne 0 -or $info.bytes -ne $audit.bytes -or $info.ops -ne $audit.ops -or $info.static_T -ne $audit.static_T -or $audit.raw_T -ne ($parent.raw_T-409)){throw "S1 candidate resources mismatch $actual"}
Move-Item -LiteralPath $member -Destination 'dqi.kmb'
foreach($folder in @('stack','stack\local','jet','receipts')){
  Get-ChildItem -LiteralPath $folder -Filter '*.kmb' -File | ForEach-Object {Remove-Item -LiteralPath $_.FullName}
}
Copy-Item -LiteralPath $resources -Destination 'dqi.resources.json'
Write-Host "Verified dqi.kmb SHA-256 $actual"
if($Verify){
    & .\screen.ps1 -Data $Data -WslPython $WslPython -Python $Python -CPUs $CPUs
    & $Python -B qualify.py --official $Data --wsl-python $WslPython --threads 2 --cpus $CPUs --action official
    if($LASTEXITCODE){throw 'Official qualification skipped or failed.'}
    & .\breakdown.ps1 -Python $Python -Tally
}