# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$ref93=Join-Path (Split-Path -Parent $PSScriptRoot) 'chem_astra_gpu93_disjoint_even_and_unpinned_v8'
foreach($dll in 'hybrid77.dll','planes89.dll'){
    Copy-Item -LiteralPath (Join-Path $ref93 $dll) -Destination (Join-Path $PSScriptRoot $dll)
}
if ((Get-FileHash hybrid77.dll).Hash -ne '5B91EE101A61F39791765615BDE96C4B2E9442A5A974FD4B8812FAA957F7AD03'){throw 'Steering library changed'}
if ((Get-FileHash planes89.dll).Hash -ne '084CBBC1FC7662DDBA8989DEE83424C4397CAC590EC7CBE7E5308F67D872D562'){throw 'Paired-plane library changed'}
foreach($stem in 'leader','bank94'){
    & g++ -std=c++20 -O3 -march=native -mstackrealign -shared -static -o "$stem.dll" "$stem.cpp"
    if($LASTEXITCODE -ne 0){throw "Compilation failed $stem"}
}

