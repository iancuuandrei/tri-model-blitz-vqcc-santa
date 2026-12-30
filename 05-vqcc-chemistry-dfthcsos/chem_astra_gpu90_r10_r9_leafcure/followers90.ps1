# SPDX-License-Identifier: Apache-2.0
# Run only after an admitted B archive is present.
param([Parameter(Mandatory=$true)][string]$Archive)
. "$PSScriptRoot\pilot_env.ps1"
$artifact=Get-Item -LiteralPath $Archive
if($artifact.Directory.FullName -ne $PSScriptRoot){throw 'Use a local passing table'}
$receipt=Get-Content -Raw -LiteralPath ([IO.Path]::ChangeExtension($artifact.FullName,'.official.json')) | ConvertFrom-Json
if(!$receipt.gate -or ($receipt.shape -join '/') -ne '10/127/43' -or ($receipt.mixed_at_M16 -join ',') -ne '0,0,0,0,0' -or (Get-FileHash $artifact.FullName).Hash -ne $receipt.archive_sha256){throw 'R10 gate'}
$source=Join-Path (Split-Path $PSScriptRoot) 'chem_astra_v7apex_rtx5050_allgreen'
$files='prepare83.py duo.py emit.py pair83.py chain.py topology.py transition.py grouped.py structured.py cotrain.py codes.py coupled.py fine.py parallel_fit.py offset_fit.py restore.py cost80.py trace80.py leaders.py short_leaders.py fusion80.py chains80.py compact.py speed83.py order.py scoreboard.py gates77.py synth.py beam.py paired.py gauge.py common.py resources.py build.py fastbuild.py chain.cpp hybrid77.cpp planes.cpp trellis.cpp speed83.cpp'.Split(' ')
$hashes=@{}
Get-Content "$source\SHA256SUMS.txt" | ForEach-Object {$hash,$file=$_ -split '  ',2;$hashes[$file]=$hash}
foreach($file in $files){
    if(!(Test-Path -LiteralPath $file)){
        if((Get-FileHash "$source\$file").Hash -ne $hashes[$file]){throw $file}
        Copy-Item -LiteralPath "$source\$file" -Destination $PSScriptRoot
    }
}
foreach($file in 'common.py','speed83.py','leaders.py','short_leaders.py','cost80.py'){
    $body=Get-Content -Raw -LiteralPath $file
    $body=$body.Replace("os.environ['CUDA_VISIBLE_DEVICES']=''","os.environ['CUDA_VISIBLE_DEVICES']='-1'").Replace("os.environ['CUDA_VISIBLE_DEVICES']==''","os.environ['CUDA_VISIBLE_DEVICES']=='-1'").Replace('444<<20','350<<20')
    $body | Set-Content -NoNewline -Encoding utf8 -LiteralPath $file
}
$base='submission_base_10_127_43'
foreach($suffix in '.npz','.official.json','.constraints.json','.widths.json'){
    if(!(Test-Path -LiteralPath ($base+$suffix))){Copy-Item -LiteralPath ([IO.Path]::ChangeExtension($artifact.FullName,$suffix)) -Destination ($base+$suffix)}
}
if(!(Test-Path hybrid77.dll)){Invoke-Astra90Cpu build.py}
if(!(Test-Path speed83.dll)){Invoke-Astra90Cpu fastbuild.py}
if(!(Test-Path "$base.emitted_ccx.json")){Invoke-Astra90Cpu emit.py "$base.npz"}
$env:V7_FAST='1'
# With 15 loaders, only 7 pairwise disjoint two-loader transitions fit.
# Six/seven use separate pairs. Eight to ten share intermediate nodes in disjoint chains.
$body=Get-Content -Raw prepare83.py
$body.Replace('0 if orient==9 else orient-1','2 if orient==9 else orient-1') | Set-Content -NoNewline -Encoding utf8 prepare83.py
foreach($m in 20,21,22){
    foreach($nf in 6,7,8,9,10){
        $tag="f$($nf)m$m"
        $orient=if($nf -le 7){9}else{1}
        if(!(Test-Path "runs\B\$tag\report.json")){Invoke-Astra90Cpu prepare83.py B "$tag/$nf/$m/15/696/$orient/10/3/24"}
        if(!(Test-Path "runs\B\fit$tag\report.json")){Invoke-Astra90Cpu duo.py B "$tag/fit$tag/3/3/0"}
        $f=(Get-Content -Raw "runs\B\fit$tag\report.json"|ConvertFrom-Json).archive
        if($f){Invoke-Astra90Cpu emit.py $f}
    }
}

