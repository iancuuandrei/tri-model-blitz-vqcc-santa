# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$PSScriptRoot
$env:TMP=$PSScriptRoot
g++ -O3 -march=native -std=c++17 -shared -static -o moves138.dll moves138.cpp
if($LASTEXITCODE){throw 'build failed'}
foreach ($stage in 'prepare.py','raw138.py','check138.py','circuits138.py','deep138.py','relax138.py','dual138.py','confirm138.py','audit138.py','report138.py','chart138.py','manifest.py'){
  if ($stage -eq 'circuits138.py') { & .\stage138.ps1; continue }
  python -B -u $stage
  if($LASTEXITCODE){throw "failure at $stage"}
}




