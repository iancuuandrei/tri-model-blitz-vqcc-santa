# SPDX-License-Identifier: Apache-2.0
Set-Location $PSScriptRoot
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:TMP=$env:TEMP=$env:TMPDIR=$env:PYTHONPATH=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$procId=[int](Get-Content 'logs\promote.pid')
Wait-Process -Id $procId -ErrorAction SilentlyContinue
& python -B -u independent149.py
exit $LASTEXITCODE
