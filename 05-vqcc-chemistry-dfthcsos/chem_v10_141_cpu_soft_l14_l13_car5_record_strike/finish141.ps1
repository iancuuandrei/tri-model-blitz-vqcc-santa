# SPDX-License-Identifier: Apache-2.0
param([int]$AfterPID=0)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
if($AfterPID){Wait-Process -Id $AfterPID -ErrorAction SilentlyContinue}
function Invoke-CPU141 {
    param([string]$Label,[string]$FileName,[string]$Arg1='')
    Add-Content -LiteralPath pipeline.log -Value ("{0:o} {1} starting" -f (Get-Date),$Label)
    if($Arg1){python -B -u $FileName $Arg1 1> "$Label.log" 2> "$Label.err"}
    else{python -B -u $FileName 1> "$Label.log" 2> "$Label.err"}
    $code=$LASTEXITCODE
    Add-Content -LiteralPath pipeline.log -Value ("{0:o} {1} exited {2}" -f (Get-Date),$Label,$code)
}
if(-not(Test-Path tight.json)){Invoke-CPU141 tight tight141.py}
if((Test-Path race.json) -and @((Get-Content race.json -Raw | ConvertFrom-Json)).Count -eq 15){
    if(-not(Test-Path family.json)){Invoke-CPU141 family compile141.py finalize}
    if((Test-Path family.json) -and -not(Test-Path best.zip)){Invoke-CPU141 official release141.py}
}
Invoke-CPU141 upgrades upgrade141.py
Invoke-CPU141 ladder ladder141.py
