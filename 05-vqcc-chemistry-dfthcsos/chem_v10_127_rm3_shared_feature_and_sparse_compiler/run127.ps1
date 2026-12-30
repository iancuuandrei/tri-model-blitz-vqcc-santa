# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $env:TMP = $env:TMPDIR = $PSScriptRoot
foreach ($scriptName in @('safe127.py','features127.py','chem127.py','bound127.py','exact127.py','emit127.py','narrow127.py','sparse127.py','ledger127.py','report127.py')) {
    python -B -u $scriptName
    if ($LASTEXITCODE -ne 0) { throw "Failed to complete $scriptName" }
}
