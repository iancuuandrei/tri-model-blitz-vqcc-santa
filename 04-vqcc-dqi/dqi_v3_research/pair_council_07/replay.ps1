# SPDX-License-Identifier: Apache-2.0
# Windows PowerShell 7.5+, g++ (MinGW), Python 3.13 with NumPy and psutil.
param([switch]$Quick,[switch]$CheckOnly)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
function Test-SeventhCouncilArchive {
    $rows=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'RESEARCH.sha256')
    foreach($row in $rows) {
        $h,$rel=$row -split '  ',2
        if($h -notmatch '^[0-9a-f]{64}$' -or $rel -notmatch '^[A-Za-z0-9_./-]+$' -or $rel -match '\.\.|\.kmb|^/|^tmp/'){throw "Unexpected archive member $rel"}
        if((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $rel) -Algorithm SHA256).Hash -ne $h){throw "Changed file $rel"}
    }
    Write-Output "VERIFIED $($rows.Count) archived files in pair_council_07"
}
function Test-SeventhCouncilParents {
    $earlier=Join-Path (Split-Path -Parent $PSScriptRoot) 'pair_council_06'
    if ((Get-FileHash -LiteralPath (Join-Path $earlier 'RESEARCH.sha256')).Hash -ne 'B3B1D7D6791AE1C6AEF293EE8DA5A8C5DC450DDE67DEB0FEC595CA0B59D1301B'){throw 'Previous R6 manifest changed'}
    & (Join-Path $earlier 'replay.ps1') -CheckOnly
}
function Invoke-SeventhCouncilExperiment([string]$Name,[string[]]$Switches=@()){
    python -I -B guard.py "chair/$Name.py" @Switches
    if($LASTEXITCODE -ne 0){throw "Research test failed $Name"}
}
Push-Location -LiteralPath $PSScriptRoot
$priorTemp=$env:TEMP
$priorTmp=$env:TMP
$priorMode=$env:DQI_R7_REPLAY
try{
    $env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
    $env:DQI_R7_REPLAY='1'
    Test-SeventhCouncilParents
    if($CheckOnly){
        Test-SeventhCouncilArchive
        Invoke-SeventhCouncilExperiment consolidate @('--check')
        return
    }
    if(-not (Test-Path -LiteralPath 'tmp')){ $null=New-Item -ItemType Directory -Path 'tmp' }
    foreach($name in 'pencil','project_unit','close','weighted','radical','thin','sites','stairs'){
        g++ -std=c++20 -Wall -Wextra -pedantic -O3 -shared -static-libgcc -static-libstdc++ -o "tmp/$name.dll" "chair/$name.cpp"
        if($LASTEXITCODE -ne 0){throw "CPU value reference failed $name"}
    }
    $opts=@()
    if($Quick){$opts=@('--fast')}
    foreach($name in 'pencil','phase','unit','shift_moments','close','fused','weighted','series7','radical','tag_witness','compact'){
        Invoke-SeventhCouncilExperiment $name $opts
    }
    Invoke-SeventhCouncilExperiment combine ($opts+@('--forward'))
    foreach($name in 'combine','packed6','thin','sites','locator9','stairs','monic7'){
        Invoke-SeventhCouncilExperiment $name $opts
    }
    if(-not $Quick){
        Invoke-SeventhCouncilExperiment consolidate @('--check')
        Test-SeventhCouncilArchive
    }
    Test-SeventhCouncilParents
}finally{
    Pop-Location
    $env:TEMP=$priorTemp
    $env:TMP=$priorTmp
    $env:DQI_R7_REPLAY=$priorMode
}
