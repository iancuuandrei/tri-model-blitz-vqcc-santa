# SPDX-License-Identifier: Apache-2.0
param([string]$OutputName='dqi.kmb')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py=(Resolve-Path '..\..\..\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe').Path
if (!(Test-Path .\tmp)){New-Item .\tmp -ItemType Directory | Out-Null}
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
if (Test-Path .\stack){throw 'Use a fresh extraction. The compiler builds its source tree once.'}
if (Test-Path -LiteralPath $OutputName){throw 'Choose a new output file name.'}
& $py -B prepare.py stack --early
if ($LASTEXITCODE){throw 'preparation'}
& $py -B init_stack.py stack
if ($LASTEXITCODE){throw 'initialization'}
foreach($script in @('stack_config.py','wave3_config.py','adapt.py','tensor.py','test_pair67.py')){
    & $py -B $script
    if ($LASTEXITCODE){throw $script}
}
wsl.exe -e bash scope.sh bash -ec 'ulimit -v 3144704; python -Bu jet_macros.py > stack/jet-macros.log 2>&1; /usr/bin/time -v -o stack/emission-rss.txt python -Bu stack/run.py > stack/emission.log 2>&1'
if ($LASTEXITCODE){throw 'Compiler failed. See stack logs.'}
& $py -Bu local_lower.py stack > stack/lower.log
if ($LASTEXITCODE){throw 'lowering'}
& $py -Bu lower_pair.py .\stack\local\out.kmb $OutputName
if ($LASTEXITCODE){throw 'exact paired lowering'}
& $py -Bu profile.py .\stack\local\out.kmb $OutputName
if ($LASTEXITCODE){throw 'cost reconciliation'}
if ((Get-FileHash -LiteralPath $OutputName -Algorithm SHA256).Hash -ne 'b8f18d1a7b9247cafe3a6f90808fcd7e037ceafd2aae5f83a380d621e6e07cbb'){throw 'digest mismatch'}
Get-FileHash -LiteralPath $OutputName -Algorithm SHA256
