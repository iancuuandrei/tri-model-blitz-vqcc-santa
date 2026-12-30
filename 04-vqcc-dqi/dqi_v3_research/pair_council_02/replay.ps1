# SPDX-License-Identifier: Apache-2.0
# Run with PowerShell 7.5+, Python 3.13, NumPy and psutil. No submission compilation.
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
foreach ($name in 'tmp','receipts'){
    if (-not (Test-Path -LiteralPath $name)){ $null=New-Item -ItemType Directory -Path $name }
}
function Invoke-PairCouncilTest([string]$ScriptName,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$ScriptName.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Failed test $ScriptName"}
}
Invoke-PairCouncilTest 'check'
Invoke-PairCouncilTest 'check' @('--retain')
Invoke-PairCouncilTest 'tree'
Invoke-PairCouncilTest 'linked'
Invoke-PairCouncilTest 'three' @('--circuit')
Invoke-PairCouncilTest 'chain'
Invoke-PairCouncilTest 'chain' @('--space')
Invoke-PairCouncilTest 'four'
Invoke-PairCouncilTest 'filters'
Invoke-PairCouncilTest 'replay_astra'
Invoke-PairCouncilTest 'degree_ro'
Invoke-PairCouncilTest 'return_ro'
Invoke-PairCouncilTest 'plan_fusion'
Invoke-PairCouncilTest 'chain' @('--space','--fused=early')
Invoke-PairCouncilTest 'chain' @('--space','--fused=neon')
Invoke-PairCouncilTest 'limits_fusion'
Invoke-PairCouncilTest 'three' @('--circuit','--group16')
Invoke-PairCouncilTest 'phase16'
Invoke-PairCouncilTest 'chain' @('--space','--fused=group16')
Invoke-PairCouncilTest 'dyadic'
Invoke-PairCouncilTest 'audit'
