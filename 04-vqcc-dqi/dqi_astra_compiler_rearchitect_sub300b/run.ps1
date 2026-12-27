# SPDX-License-Identifier: Apache-2.0
# Windows PowerShell, Python 3.13 stdlib, native MinGW g++ with AVX2, git.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$circuit=Join-Path (Split-Path -Parent $PSScriptRoot) 'dqi_astra_wave11_q889_sub303b\dqi.kmb'
$python=(Get-Command python.exe).Source
$cc=(Get-Command g++.exe).Source
$log=Join-Path $PSScriptRoot 'replay.log'
Set-Content -LiteralPath $log -Value 'Read-only streaming analysis, no candidate emission.' -Encoding ascii
function Invoke-DqiProbe {
    param([string[]]$CommandLine)
    $message=($(Get-Date -Format o)+' '+($CommandLine -join ' '))
    Add-Content -LiteralPath $log -Value $message
    Write-Output $message
    & $python -B limit.py @CommandLine 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "Probe failed with code $LASTEXITCODE" }
}
Invoke-DqiProbe @($python,'-B','prepare.py')
foreach ($name in @('scan','flag','move','dag','back','stars','cosets','guards')) {
    Invoke-DqiProbe @($cc,'-O3','-mavx2','-std=c++17',"$name.cpp",'-o',"$name.exe")
}
Invoke-DqiProbe @('.\flag.exe',$circuit)
# Bootstrap the ordinal map from the circuit. Previous analysis files are optional.
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot 'ranges.txt'),'')
foreach ($pass in 1,2) {
    Invoke-DqiProbe @('.\scan.exe',$circuit)
    Invoke-DqiProbe @($python,'-B','bind.py')
    $h=(Get-FileHash -LiteralPath 'gates.csv' -Algorithm SHA256).Hash
    if ($pass -eq 1) { $first=$h } elseif ($first -ne $h) { throw 'T table differs between streams' }
}
foreach ($name in @('guards','move')) { Invoke-DqiProbe @(".\$name.exe",$circuit) }
foreach ($name in @('fanout','cross','equations','nodes')) { Invoke-DqiProbe @($python,'-B',"$name.py") }
foreach ($name in @('back','dag')) { Invoke-DqiProbe @(".\$name.exe",$circuit) }
foreach ($name in @('stars','cosets')) { Invoke-DqiProbe @(".\$name.exe") }
foreach ($name in @('blocked','retime','leaf_patch','leaf_test','centre_test','audit')) { Invoke-DqiProbe @($python,'-B',"$name.py") }
Invoke-DqiProbe @((Get-Command git.exe).Source,'-C','source','-c','core.autocrlf=false','apply','--check','--whitespace=nowarn',(Join-Path $PSScriptRoot 'combined.diff'))
Invoke-DqiProbe @($python,'-B','patchcheck.py')
Add-Content -LiteralPath $log -Value 'All probes passed.'
Write-Output 'All probes passed.'
