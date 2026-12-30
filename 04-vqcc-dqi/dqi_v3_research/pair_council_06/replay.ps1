# SPDX-License-Identifier: Apache-2.0
# Windows PowerShell 7.5+, g++ (MinGW), Python 3.13 with NumPy and psutil.
param([switch]$Quick,[switch]$CheckOnly)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
function Test-CouncilManifest([string]$Root) {
    $lines=Get-Content -LiteralPath (Join-Path $Root 'RESEARCH.sha256')
    foreach($line in $lines) {
        $h,$rel=$line -split '  ',2
        if($h -notmatch '^[0-9a-f]{64}$' -or $rel -notmatch '^[A-Za-z0-9_./-]+$' -or $rel -match '\.\.|\.kmb|^/'){throw "Unexpected archive member $rel"}
        if((Get-FileHash -LiteralPath (Join-Path $Root $rel) -Algorithm SHA256).Hash -ne $h){throw "Changed file $rel"}
    }
    Write-Output "VERIFIED $($lines.Count) archived files in $(Split-Path -Leaf $Root)"
}
function Test-CouncilPrior {
    $old=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_05'
    $list=Join-Path $old 'RESEARCH.sha256'
    if ((Get-FileHash -LiteralPath $list -Algorithm SHA256).Hash -ne 'ACDE3C15D898847D4DC7F8ACA7962A4D5C4A0671B92202BFC5AAB74B314DBA11'){throw 'Previous manifest changed'}
    Test-CouncilManifest $old
    $earlier=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_04'
    foreach($list in @((Join-Path $earlier 'RESEARCH.sha256'),(Join-Path $old 'LATE_R4.sha256'))){
        if($list -like '*RESEARCH.sha256' -and (Get-FileHash -LiteralPath $list).Hash -ne '215B1CFF59C6A686AA47599E06D2244069BF10B2219F813BAB223F6265BE2E48'){throw 'Previous R4 manifest changed'}
        $lines=Get-Content -LiteralPath $list
        foreach($line in $lines){
            $h,$rel=$line -split '  ',2
            if($rel -match '\.\.|\.kmb|^[\\/]|:'){throw 'Unexpected member'}
            if((Get-FileHash -LiteralPath (Join-Path $earlier $rel) -Algorithm SHA256).Hash -ne $h){throw "Changed R4 file $rel"}
        }
        Write-Output "VERIFIED R4 $($lines.Count) files"
    }
}
function Invoke-CouncilExperiment([string]$Name,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$Name.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Research test failed $Name"}
}
Push-Location -LiteralPath $PSScriptRoot
$priorTemp=$env:TEMP
$priorTmp=$env:TMP
try{
    $env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
    Test-CouncilPrior
    if($CheckOnly){
        Test-CouncilManifest $PSScriptRoot
        return
    }
    foreach($folder in 'tmp','receipts'){
        if(-not (Test-Path -LiteralPath $folder)){ $null=New-Item -ItemType Directory -Path $folder }
    }
    foreach($name in 'frontier','tower','root_ref','restore','chart','small','norm','cosets'){
        g++ -std=c++20 -Wall -Wextra -pedantic -O2 -shared -static-libgcc -static-libstdc++ -o "tmp/$name.dll" "chair/$name.cpp"
        if($LASTEXITCODE -ne 0){throw "CPU value reference failed $name"}
    }
    $opts=@()
    if($Quick){$opts=@('--fast')}else{Invoke-CouncilExperiment lowproj}
    foreach($name in 'fixtures','fixtures9','tower','tail','labels8','tail8','roll'){
        Invoke-CouncilExperiment $name $opts
    }
    Invoke-CouncilExperiment end_to_end $opts
    foreach($variant in '--eight','--roll','--tower'){
        Invoke-CouncilExperiment end_to_end ($opts+@($variant))
    }
    foreach($name in 'root_join','restore','defer','chart','mask','subspace','small','norm','obstruction'){
        Invoke-CouncilExperiment $name $opts
    }
    if(-not $Quick){Invoke-CouncilExperiment consolidate}
    Test-CouncilPrior
}finally{
    Pop-Location
    $env:TEMP=$priorTemp
    $env:TMP=$priorTmp
}
