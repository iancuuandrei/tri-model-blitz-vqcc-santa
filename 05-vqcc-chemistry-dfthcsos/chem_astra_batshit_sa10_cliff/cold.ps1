# SPDX-License-Identifier: Apache-2.0
param([string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$isolated = Join-Path $root 'cold-numeric-replay'
if (Test-Path -LiteralPath $isolated) { throw 'Use an empty replay folder.' }
New-Item -ItemType Directory -Path $isolated | Out-Null
New-Item -ItemType Directory -Path "$isolated\strict" | Out-Null
$env:DFTHCSOS=(Resolve-Path -LiteralPath "$root\..\..\data\official\verifiers\dfthcsos").Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUDA_CACHE_PATH="$isolated\.cuda"
$env:TEMP=$isolated
$env:TMP=$isolated
$files='raw.py prepare.py launch.py fit.py metrics.py cone.py solve_sos.py wide_diagnostics.py roundwide.py promote.py screen.py selected.py retrain.py discrete.py qat.py canonical.py ten.py strict\chem.py selection.json'
foreach($file in $files.Split(' ')){Copy-Item -LiteralPath "$root\$file" -Destination "$isolated\$file"}
Set-Location -LiteralPath $isolated
if (Get-ChildItem -Filter '*.npz' -Recurse) { throw 'Array input detected.' }
& $Python -B -u selected.py 10 *> 'train.log'
if($LASTEXITCODE -ne 0){Get-Content train.log -Tail 18; throw 'Cold training failed.'}
$files='reference.npz r3b316c139.npz r3b316c139_s3.npz r3b316c139_s3_fix10.npz r3b316c139_s3_fix10_pol.npz r3b316c139_s3_fix10_pol_sparse.npz r3b316c139_s3_fix10_pol_sparse_more.npz clean10.npz'
$report=foreach($file in $files.Split(' ')){
    $a=(Get-FileHash -LiteralPath "$root\$file").Hash
    $b=(Get-FileHash -LiteralPath "$isolated\$file").Hash
    [pscustomobject]@{file=$file;original=$a;rerun=$b;identical=($a -eq $b)}
}
$report | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath "$root\cold_evidence.json" -Encoding utf8
Get-Content train.log -Tail 6
$report | Format-Table file,identical

