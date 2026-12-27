# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Data,
 [Parameter(Mandatory)][string]$WslPython,
 [string]$Python='python.exe',
 [string]$CPUs='0,1',
 [switch]$Verify
)
$ErrorActionPreference='Stop'
$Data=(Resolve-Path -LiteralPath $Data).Path
$Python=(Get-Command $Python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path tmp,receipts | Out-Null
if(Test-Path -LiteralPath 'stack\full.kmb'){throw 'Use a fresh extraction.'}
$env:TMP=$env:TEMP=$env:TMPDIR=Join-Path $PSScriptRoot 'tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:DQI_BASE='0'
$env:MODE_SCAN='1'
$env:DQI_TRACE='1'
$env:WIDTH='889'
function Invoke-SourceStep([string[]]$Params){
    & $Python -B limit.py $Python -uB @Params
    if($LASTEXITCODE){throw "Error at $($Params[0]), exit code $LASTEXITCODE"}
}
Invoke-SourceStep @('inputs.py')
Invoke-SourceStep @('check_polynomials.py')
Invoke-SourceStep @('provision.py',$Data)
Invoke-SourceStep @('sat_prove_polarized_gf16_r5.py')
Invoke-SourceStep @('coefficient_replay.py')
$env:WSLENV='OFFICIAL/u:PY/u:CPUS/u:WIDTH/u:DQI_TRACE/u:DQI_BASE/u:MODE_SCAN/u:PYTHONHASHSEED/u'
$env:OFFICIAL='/mnt/'+$Data.Substring(0,1).ToLowerInvariant()+$Data.Substring(2).Replace('\','/')
$env:PY=$WslPython
$env:CPUS=$CPUs
wsl.exe -e bash scope.sh bash -ec 'for check in test_narrow19.py test_fused19.py test_inverse20.py test_reduced17.py test_fused.py test_phase77.py test_retire.py test_lift64.py test_pair67.py test_stream.py test17.py test_hoist5.py; do "$PY" -uB "$check"; done; bash emit.sh'
if($LASTEXITCODE){throw 'WSL unit checks or emission failed.'}
Invoke-SourceStep @('local_lower.py','stack')
& $Python -B limit.py rustc --edition=2021 -O -C codegen-units=1 -o tmp\cache.exe cache11.rs
if($LASTEXITCODE){throw 'cache compiler'}
Invoke-SourceStep @('cache11.py')
Invoke-SourceStep @('audit_calls.py','receipts\accounting')
Invoke-SourceStep @('sites.py')
$member=(Get-Content 'stack\lowering.json' -Raw | ConvertFrom-Json).selected
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
$expected=Get-Content -LiteralPath 'expected.json' -Raw | ConvertFrom-Json
$resources=[IO.Path]::ChangeExtension($member,'.resources.json')
$info=Get-Content -LiteralPath $resources -Raw | ConvertFrom-Json
if($actual -ne $expected.sha256 -or $info.sha256 -ne $actual -or $info.Q -ne 889 -or $info.ops -ne $expected.ops -or $info.static_T -ne $expected.static_T){throw "Rebuild mismatch $actual"}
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
    Invoke-SourceStep @('tally.py')
}