# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
foreach($stem in 'hybrid77','planes89','leader'){
    $arch=if($stem -eq "planes89"){"-march=x86-64-v2"}else{"-march=native"}
    & g++ -std=c++20 -O3 $arch -mstackrealign -shared -static -o "$stem.dll" "$stem.cpp"
    if($LASTEXITCODE -ne 0){throw "Compilation failed $stem"}
}


