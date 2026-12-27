# SPDX-License-Identifier: Apache-2.0
param(
 [Parameter(Mandatory)][string]$Official,
 [string]$Python='python.exe',
 [string]$Km='',
 [string]$WslPython='',
 [string]$CPUs='0,2',
 [switch]$Verify,
 [switch]$LinuxBuilder,
 [switch]$Search
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$Official=(Resolve-Path -LiteralPath $Official).Path
$Python=(Get-Command $Python).Source
New-Item -ItemType Directory -Force -Path tmp,receipts | Out-Null
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='0'
$env:DQI_BASE='0'
$env:MODE_SCAN='1'
$env:DQI_TRACE='1'
$env:WIDTH='889'
function Assert-BuildStep([string]$Name){
    if($LASTEXITCODE -ne 0){throw "Error at $Name, exit code $LASTEXITCODE"}
}
if(Test-Path -LiteralPath 'dqi.kmb'){throw 'Use an empty extraction for the source rebuild.'}
if(($LinuxBuilder -or $Verify) -and !$WslPython){throw 'Pass -WslPython for Linux execution.'}
& $Python -B check_members.py
Assert-BuildStep 'member hashes'
& $Python -B provision.py $Official
Assert-BuildStep 'source extraction and official file hashes'
& $Python -uB sat_prove_polarized_gf16_r5.py > receipts\sat_witness.log
Assert-BuildStep 'arithmetic witnesses'
& $Python -uB coefficient_replay.py
Assert-BuildStep 'fixed coefficient reconstruction'
& $Python -B proof.py > receipts\certificates.log
Assert-BuildStep 'combinatorial certificates'
if($LinuxBuilder){
    $env:WSLENV='OFFICIAL/u:PY/u:CPUS/u:WIDTH/u:DQI_TRACE/u:DQI_BASE/u:MODE_SCAN/u:PYTHONHASHSEED/u'
    $env:OFFICIAL='/mnt/'+$Official.Substring(0,1).ToLowerInvariant()+$Official.Substring(2).Replace('\','/')
    $env:PY=$WslPython
    $env:CPUS=$CPUs
    wsl.exe -e bash scope.sh bash -ec '"$PY" -uB test_inverse20.py && "$PY" -uB test_fused.py && "$PY" -uB test_phase77.py && "$PY" -uB test_retire.py && "$PY" -uB test_lift64.py && "$PY" -uB test_stream.py && "$PY" -uB test_trace_scan.py && bash emit.sh'
    Assert-BuildStep 'unit checks and Linux emission'
} else {
    if(!$Km){
        Push-Location 'vendor\native'
        try {
            & $Python -B setup.py build_ext --inplace
            Assert-BuildStep 'native Kickmix module'
        } finally { Pop-Location }
        $Km=(Resolve-Path -LiteralPath 'vendor\native').Path
    } else { $Km=(Resolve-Path -LiteralPath $Km).Path }
    $env:PYTHONPATH="$Km;$PSScriptRoot\vendor\scripts;$PSScriptRoot;$env:PYTHONPATH"
    foreach($check in 'test_inverse20.py','test_fused.py','test_phase77.py','test_retire.py','test_lift64.py','test_stream.py','test_trace_scan.py','jet_macros.py'){
        & $Python -uB $check
        Assert-BuildStep $check
    }
    & $Python -uB stack\code\component.py --src "$PSScriptRoot\stack\conf_build" --official $Official --out "$PSScriptRoot\stack" fullnp
    Assert-BuildStep 'full source emission'
}
& $Python -uB local_lower.py stack
Assert-BuildStep 'terminal and jet passes'
& $Python -B audit_calls.py receipts\accounting
Assert-BuildStep 'stage audit'
& $Python -B sites.py
Assert-BuildStep 'site audit'
& $Python -uB compact.py
Assert-BuildStep 'classical comparator compaction'
$ledger=Get-Content 'dqi.resources.json' -Raw | ConvertFrom-Json
$actual=(Get-FileHash -LiteralPath 'dqi.kmb' -Algorithm SHA256).Hash.ToLowerInvariant()
$expected=(Get-Content -LiteralPath 'expected.json' -Raw | ConvertFrom-Json).sha256
if($actual -ne $expected -or $ledger.sha256 -ne $actual -or $ledger.Q -ne 889){throw "Rebuild mismatch $actual. Expected $expected"}
Write-Host "Rebuilt dqi.kmb with SHA-256 $actual"
if($Search){ & .\search.ps1 }
if($Verify){ & .\certify.ps1 -Official $Official -Python $Python -WslPython $WslPython -CPUs $CPUs }
