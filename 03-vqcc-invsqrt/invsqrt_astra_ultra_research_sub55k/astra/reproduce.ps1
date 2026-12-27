$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
# Use in a fresh source extraction. JSON timestamps and peak working sets can vary.
foreach ($file in @('fast','bound','rank_family','native','replay','official_ref','dual','bkm','bkm_more','cellsearch','prefix','suffix','folding','flat','extension','audit')) {
    python -B -u "$file.py"
    if ($LASTEXITCODE -ne 0) {throw "Failure in $file"}
}
foreach ($file in @('run.dll','replay.dll','bkm.dll','flat.dll')) {
    $target = Join-Path $PSScriptRoot $file
    if (Test-Path -LiteralPath $target) {Remove-Item -LiteralPath $target}
}


