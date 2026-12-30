# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$root=$PSScriptRoot
$env:TMP=$root
$env:TEMP=$root
Set-Location -LiteralPath $root
$record=Get-Content -Raw -LiteralPath audit.json | ConvertFrom-Json -AsHashtable
$names='(audit85|bridge85|cpu_torch85|tests85|run85|train85|trust85|terminal85|triple85|strong85|control85|resume85|emit85|scale6_85|build85|publish85|package85)\.py'
$live=@(Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.Name -match '^(python|pythonw|g\+\+|cc1plus|ld|as|collect2)\.exe$' -and
    ($_.CommandLine -match [regex]::Escape($root) -or $_.CommandLine -match $names -or $_.CommandLine -match 'omega_perm85\.cpp')
})
if ($live.Count) {throw 'Local compute workers have not exited'}
$record.process_exit=@{checked_utc=(Get-Date).ToUniversalTime().ToString('o');lingering_workers=$live.Count;method='Joined all tracked sessions and checked native process names and command lines for workspace workers'}
$s=Split-Path -Parent $root
$ref82=Join-Path $s 'chem_astra82_l6_l12_discrete_solver'
$ref80=Join-Path $s 'chem_astra80_cartesian_subtrees_and_compiler'
$ref78=Join-Path $s 'chem_astra_v6apex_rtx5050_allgreen'
$ref79=Join-Path $s 'chem_astra79_sub170ccx_and_tree_lab'
$pins=@{}
function Test-OmegaSourceMatch([string]$localName,[string]$externalName) {
    $v=(Get-FileHash -LiteralPath $externalName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($v -ne (Get-FileHash -LiteralPath $localName -Algorithm SHA256).Hash) {throw "Source mismatch $localName"}
    $pins[$externalName]=$v
}
foreach ($n in 37,42) {
    $f="submission_base_11_127_$n.npz"
    Test-OmegaSourceMatch $f (Join-Path $ref78 $f)
}
Test-OmegaSourceMatch 'tree_max_followers.npy' (Join-Path $ref79 'tree_max_followers.npy')
foreach ($f in 'bank_solver82.py','bank_solver82.cpp','bank_solver82.zip','bank_solver82_v2.dll','common.py','score82.py','structured82.py','chain82.py','emit82.py','static82.py','recover82.py','refit82.py'){
    Test-OmegaSourceMatch $f (Join-Path $ref82 $f)
}
foreach ($f in 'v7_tools80.py','chains80.py','trace80.py','price_transition.py','partial80.py'){
    Test-OmegaSourceMatch $f (Join-Path $ref80 $f)
}
foreach ($f in Get-ChildItem -Path 'tables\ref_*.npz'){
    Test-OmegaSourceMatch $f.FullName (Join-Path $ref82 ('tables\'+$f.Name.Substring(4)))
}
$record.reference_matches=$pins
foreach ($f in 'REPLAY85.md','OMEGA_COTRAIN_REPORT.md','NOTICE.85','omega_cotrain85.zip','seal85.ps1','comparison85.html','package85.py','publish85.py','chart85.py'){
    $record.sha256[$f]=(Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash.ToLowerInvariant()
}
if ($record.best.archive_sha256 -ne (Get-FileHash -LiteralPath 'best_omega_cpu_table.npz').Hash){throw 'Best table mismatch'}
$record | ConvertTo-Json -Depth 40 | Set-Content -LiteralPath 'audit.json' -Encoding utf8NoBOM
$h=(Get-FileHash -LiteralPath 'audit.json').Hash.ToLowerInvariant()
"$h  audit.json" | Set-Content -LiteralPath 'audit.sha256' -Encoding ascii
Write-Output "audit $h"
Write-Output "lingering $($live.Count)"
Write-Output "matched $($pins.Count)"
