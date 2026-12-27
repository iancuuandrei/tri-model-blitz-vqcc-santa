# SPDX-License-Identifier: Apache-2.0
param([switch]$Research, [switch]$Official,
      [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force -Path .\tmp,.\analysis,.\output | Out-Null
$env:TMP = (Resolve-Path .\tmp).Path
$env:TEMP = $env:TMP
function Invoke-NativeStudy([string]$Script, [string[]]$Params = @()) {
    & $Python -B -u $Script @Params
    if ($LASTEXITCODE -ne 0) {throw "Failure in $Script"}
}
function Invoke-KickmixStep([string]$Script, [string]$Name = "") {
    & wsl.exe --exec /bin/bash $Script $Name
    if ($LASTEXITCODE -ne 0) {throw "Failure in $Script $Name"}
}
if ($Research) {
    foreach ($item in @('packing.py','packed32.py','packed30.py','radix4.py','carrysave.py','reciprocal.py','minimax.py','coverage.py','carrysearch.py','carryplan.py','schedule.py')) {
        Invoke-NativeStudy -Script $item
    }
}
Invoke-NativeStudy -Script 'build.py'
Invoke-KickmixStep -Script 'check.sh' -Name 'output'
Invoke-NativeStudy -Script 'build.py' -Params @('--folder','rebuild','--skip-sample')
Invoke-KickmixStep -Script 'check.sh' -Name 'rebuild'
$first = (Get-FileHash .\output\invsqrt.kmb).Hash
$second = (Get-FileHash .\rebuild\invsqrt.kmb).Hash
if ($first -ne $second) {throw "Binary rebuild mismatch"}
Invoke-NativeStudy -Script 'verify_windows.py'
if ($Research) {Invoke-NativeStudy -Script 'rowaudit.py'}
if ($Official) {Invoke-KickmixStep -Script 'official.sh'}
