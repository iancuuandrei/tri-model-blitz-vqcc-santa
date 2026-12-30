# SPDX-License-Identifier: Apache-2.0
# Windows PowerShell 7.5+, MinGW g++ with C++20, Python 3.13 + numpy and psutil.
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
if(-not (Test-Path -LiteralPath $env:TMP)){ $null=New-Item -ItemType Directory -Path $env:TMP }
g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o .\tmp\unit_derivative.dll .\chair\obstructions.cpp
if ($LASTEXITCODE -ne 0){throw "C++ compile failed"}
python -I -B chair/measure.py
if ($LASTEXITCODE -ne 0){throw "Unit derivative check failed"}
python -I -B chair/scan.py
if ($LASTEXITCODE -ne 0){throw "Scan check failed"}
python -I -B chair/scan.py --scaled
if ($LASTEXITCODE -ne 0){throw "Scaled scan failed"}
python -I -B chair/obstructions.py
if ($LASTEXITCODE -ne 0){throw "Obstructions check failed"}
python -I -B chair/scan.py --field
if ($LASTEXITCODE -ne 0){throw "Field-indexed scan check failed"}
g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o .\tmp\reference.dll .\chair\reference.cpp
if ($LASTEXITCODE -ne 0){throw "Classical reference compile failed"}
python -I -B chair/shear.py
if ($LASTEXITCODE -ne 0){throw "Conditional residual update check failed"}


python -I -B chair/degree.py
if ($LASTEXITCODE -ne 0){throw "Degree certificate check failed"}
python -I -B chair/catalogue.py
if ($LASTEXITCODE -ne 0){throw "Catalogue check failed"}

python -I -B chair/audit.py
if ($LASTEXITCODE -ne 0){throw "Local reconciliation failed"}
