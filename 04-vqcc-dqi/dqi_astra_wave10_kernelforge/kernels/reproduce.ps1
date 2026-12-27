# SPDX-License-Identifier: Apache-2.0
param([string]$Python='python.exe',[switch]$Search,[switch]$Kickmix)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force -Path tmp,receipts | Out-Null
$env:TMP=$env:TEMP=$env:TMPDIR=(Join-Path $PWD 'tmp')
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUDA_VISIBLE_DEVICES='-1'
function Confirm-KernelStep([string]$Name){
    if($LASTEXITCODE -ne 0){throw "$Name failed with exit code $LASTEXITCODE"}
}
foreach($unit in @('norms','prefix','derive20','replay','cosets','local_wr','local_flat','flip','quotient','narrow','last9','phase','cubic')){
    & g++.exe -std=c++20 -march=native -O3 "kernels/$unit.cpp" -o "tmp/$unit.exe"
    Confirm-KernelStep $unit
}
& .\tmp\norms.exe | Tee-Object receipts/norms.log
Confirm-KernelStep 'norm classification'
& .\tmp\derive20.exe receipts/norm-planes.txt | Tee-Object receipts/derived.log
Confirm-KernelStep 'norm rederivation'
& .\tmp\prefix.exe all | Tee-Object receipts/prefix.log
Confirm-KernelStep 'prefix'
& .\tmp\replay.exe kernels/verified/inv6.kmx kernels/verified/parent.kmx kernels/verified/inv6c.kmx kernels/verified/parentc.kmx kernels/verified/lift64.kmx kernels/verified/fused.kmx kernels/verified/retire.kmx kernels/verified/fresh17r.kmx kernels/verified/inv6r.kmx kernels/verified/parentr.kmx | Tee-Object receipts/replay-all.log
Confirm-KernelStep 'symbolic phase'
& .\tmp\phase.exe kernels/verified/phase77.kmx | Tee-Object receipts/phase77-symbolic.log
Confirm-KernelStep 'quotient coefficients'
& .\tmp\cosets.exe kernels/seeds/wr0.dat receipts/wr-cosets.dat | Tee-Object receipts/wr-cosets.log
Confirm-KernelStep 'cosets'
& .\tmp\local_wr.exe kernels/seeds/wr0.dat | Tee-Object receipts/local-wr.log
Confirm-KernelStep 'local bilinear'
foreach($unit in @('local_pair','span','one_more','pair_extension','local_polar','bounds')){
    & $Python -uB "kernels/$unit.py" > "receipts/replay-$unit.log"
    Confirm-KernelStep $unit
}
Get-Content 'receipts/multiple.tsv' | .\tmp\local_flat.exe | Tee-Object receipts/local-flat.log
Confirm-KernelStep 'local exterior'
if ($Search) {
    & $Python -B kernels/cubic_degree.py > receipts/cubic-degree.log
    Confirm-KernelStep 'cubic algebraic degrees'
    & .\tmp\cubic.exe > receipts/cubic.log
    Confirm-KernelStep 'cubic tower'
    & .\tmp\narrow.exe receipts/orbit-planes.txt > receipts/narrow-all.log
    Confirm-KernelStep 'two raw coordinates'
    & .\tmp\last9.exe receipts/narrow-open.txt > receipts/last9.log
    Confirm-KernelStep 'remaining 107 cases'
    & .\tmp\quotient.exe | Tee-Object receipts/quotient.log
    Confirm-KernelStep 'half restriction'
    foreach($unit in @('extra_seeds','sat_inverse','pair_sat')){
        & $Python -uB "kernels/$unit.py" > "receipts/replay-$unit.log"
        Confirm-KernelStep $unit
    }
    & $Python -uB kernels/pair_sat.py --dual > receipts/replay-pair-sat-dual.log
    Confirm-KernelStep 'dual selection SAT'
    & .\kernels\run_graph.ps1 -Scale 6
}
if ($Kickmix) {
    & $Python -uB kernels/test_pairs.py
    Confirm-KernelStep 'all-pairs native'
    & g++.exe -std=c++20 -march=native -O3 folded/research/wave10/inv_export.cpp -o tmp/inv_export.exe
    Confirm-KernelStep 'old 17-gate representatives'
    & .\tmp\inv_export.exe > receipts/old17-choices.txt
    Confirm-KernelStep 'export choices'
    foreach($check in 'layout17','repack17'){
        & $Python -uB "kernels/$check.py" > "receipts/replay-$check.log"
        Confirm-KernelStep $check
    }
    Push-Location folded
    try {
        foreach($unit in @('test_inverse20','test_reduced17','test_fused','test_phase77','test_retire','test_lift64','test_stream')){
            & $Python -uB "$unit.py"
            Confirm-KernelStep $unit
        }
    } finally {Pop-Location}
}