# SPDX-License-Identifier: Apache-2.0
# Windows PowerShell 7.5+, g++ (MinGW), Python 3.13 with NumPy and psutil.
param([switch]$Quick,[switch]$CheckOnly)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
foreach($folder in 'tmp','receipts'){
    if(-not (Test-Path -LiteralPath $folder)){ $null=New-Item -ItemType Directory -Path $folder }
}
function Test-CouncilFourArchive {
    $old=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_04'
    $list=Join-Path $old 'RESEARCH.sha256'
    if ((Get-FileHash -LiteralPath $list -Algorithm SHA256).Hash -ne '215B1CFF59C6A686AA47599E06D2244069BF10B2219F813BAB223F6265BE2E48'){throw 'Previous manifest changed'}
    $lines=Get-Content -LiteralPath $list
    foreach($line in $lines){
        $h,$rel=$line -split '  ',2
        if($rel -match '\.\.|\.kmb|^[\\/]|:'){throw 'Unexpected archive member'}
        if((Get-FileHash -LiteralPath (Join-Path $old $rel) -Algorithm SHA256).Hash -ne $h){throw "Archived input changed $rel"}
    }
    $late=Get-Content -LiteralPath 'LATE_R4.sha256'
    foreach($line in $late){
        $h,$rel=$line -split '  ',2
        if($rel -notmatch '^neon_(global|quintic|fusion)/[a-zA-Z0-9_]+\.(md|json|py)$'){throw 'Unexpected member of the late reports'}
        if((Get-FileHash -LiteralPath (Join-Path $old $rel) -Algorithm SHA256).Hash -ne $h){throw "Changed R4 dependency $rel"}
    }
    Write-Output "VERIFIED prior files $($lines.Count), late reports $($late.Count)"
}
function Invoke-ResearchCheck([string]$Name,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$Name.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Research test failed $Name"}
}
Test-CouncilFourArchive
if($CheckOnly){
    $sealed=Join-Path $PSScriptRoot 'RESEARCH.sha256'
    if(Test-Path -LiteralPath $sealed){
        $lines=Get-Content -LiteralPath $sealed
        foreach($line in $lines){
            $h,$rel=$line -split '  ',2
            if($rel -match '\.\.|\.kmb|^[\\/]|:'){throw 'Unexpected member'}
            if((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $rel) -Algorithm SHA256).Hash -ne $h){throw "Changed research file $rel"}
        }
        Write-Output "VERIFIED sealed files $($lines.Count)"
    }
    return
}
foreach($name in 'ordered','anchors','numerator','confluent','projector','tree','tree_witt'){
    $src=if($name -eq 'ordered'){'../pair_council_04/chair/ordered.cpp'}else{"chair/$name.cpp"}
    g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o "tmp/$name.dll" $src
    if($LASTEXITCODE -ne 0){throw "CPU value reference failed $name"}
}
if($Quick){
    foreach($name in 'anchors','confluent','projector','tree','tree_witt','anchor_chain','numerator_chain','compatible_chain','linked_H','quintic','suffix','council_chain'){Invoke-ResearchCheck $name @('--fast')}
    foreach($name in 'phaseU','phaseN'){Invoke-ResearchCheck $name @('--quick')}
}else{
    foreach($name in 'anchors','confluent','projector','tree','tree_witt','phaseU','phaseN','anchor_chain','numerator_chain','compatible_chain','consolidate','linked_H','quintic','block_bound','suffix','council_chain','join','recheck'){Invoke-ResearchCheck $name}
}
Test-CouncilFourArchive
