# SPDX-License-Identifier: Apache-2.0
param([string]$Python,[string]$Km,[string]$Data,[string]$Sim,[switch]$SkipSmoke)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH="$Km;$PSScriptRoot\vendor\scripts;$PSScriptRoot"
$env:OFFICIAL=$Data
$env:KICKMIX_ENGINE_CACHE="$PSScriptRoot\tmp\engine-cache"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='2'
$env:PYTHONHASHSEED='0'
$env:TEMP="$PSScriptRoot\tmp"
$env:TMP=$env:TEMP
$selected=(Get-Content -LiteralPath stack\lowering.json -Raw | ConvertFrom-Json).selected
if(-not $SkipSmoke){
    & $Python -B limit.py $Python -uB smoke.py $Sim
    if($LASTEXITCODE){throw 'native smoke'}
}
& $Python -B limit.py $Python -uB validate.py engine $selected --threads 2
if($LASTEXITCODE){throw 'engine'}
