# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
.\build96.ps1
foreach($stem in 'tags96','trellis96','price98','bank98'){
 & g++ -std=c++20 -O3 -march=native -mstackrealign -shared -static -o "$stem.dll" "$stem.cpp"
 if($LASTEXITCODE -ne 0){throw "Compilation failed $stem"}
}
& $py -u -B unit96.py
if($LASTEXITCODE -ne 0){throw 'unit test'}


