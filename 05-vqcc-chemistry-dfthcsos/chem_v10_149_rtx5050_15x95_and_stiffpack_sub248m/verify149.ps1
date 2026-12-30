# SPDX-License-Identifier: Apache-2.0
param([string]$name='H1fit')
Set-Location $PSScriptRoot
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:TMP=$env:TEMP=$env:TMPDIR=$env:PYTHONPATH=$PSScriptRoot
foreach($file in 'family149','faults144','official149'){
  & python -B -u "$file.py" $name
  if($LASTEXITCODE -ne 0){throw "$file failed"}
}
