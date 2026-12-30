# SPDX-License-Identifier: Apache-2.0
param([string[]]$Stages=@('core88','atlas88','geometry88','witness88','sign88','floor88','one88','two88','shapeplus88','lock88','headroom88','dual88','subspace88','sens88','lambda88','focused88','copy88','refine6','deep6','validate88','handoff88','extend36','audit88','replay88','report88'))
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
if ($Stages -contains 'geometry88') {
    python -B build88.py
    if ($LASTEXITCODE) {throw 'Native build failed'}
}
foreach($Stage in $Stages) {
    Write-Output ("Start {0} {1}" -f $Stage,(Get-Date -Format o))
    if ($Stage -eq 'replay88') {
        python -B -u replay88.py sixbit_witness.npz scaled_submission_base_11_127_37.npz scaled_submission_base_11_127_42.npz f10_onebody_retained.npz f10_onebody_unrestricted.npz lock_tables\stiffness_42_4_16_12.npz | Set-Content -Encoding utf8 -LiteralPath .\raw_readback.jsonl
    } else {
        python -B -u ($Stage+'.py')
    }
    if ($LASTEXITCODE) {throw "$Stage failed"}
}
