# SPDX-License-Identifier: Apache-2.0
# Run in the assigned directory, with sibling Apache projects available.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:TEMP = $PSScriptRoot
$env:TMP = $PSScriptRoot
$env:TMPDIR = $PSScriptRoot
$env:COUNT_LIVE = '1'
function Invoke-CompilerStage {
    & python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Stage failed with exit $LASTEXITCODE" }
}
Invoke-CompilerStage modshift_compile.py
Invoke-CompilerStage audit120.py
Invoke-CompilerStage upgrade120.py 38 dense all
Invoke-CompilerStage dense120.py
Invoke-CompilerStage matrix120.py
Invoke-CompilerStage boundaries120.py
Invoke-CompilerStage strict120.py
Invoke-CompilerStage variable120.py
Invoke-CompilerStage chain120.py build
Invoke-CompilerStage tag120.py
foreach ($family in 'shared64','tag5','tag8','tag15','champion') {
    Invoke-CompilerStage chain120.py $family
}
Invoke-CompilerStage phase120.py
Invoke-CompilerStage api_test120.py
Invoke-CompilerStage publish120.py
Invoke-CompilerStage check120.py
