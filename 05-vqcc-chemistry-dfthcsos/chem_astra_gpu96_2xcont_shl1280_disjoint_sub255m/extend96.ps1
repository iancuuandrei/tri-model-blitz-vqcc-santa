# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
& $py -B native96.py
foreach($stem in 'tags96','trellis96'){
 & g++ -std=c++20 -O3 -march=native -mstackrealign -shared -static -o "$stem.dll" "$stem.cpp"
 if($LASTEXITCODE -ne 0){throw "Compilation failed $stem"}
}

