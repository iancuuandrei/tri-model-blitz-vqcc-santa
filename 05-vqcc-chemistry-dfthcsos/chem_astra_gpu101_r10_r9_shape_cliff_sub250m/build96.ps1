# SPDX-License-Identifier: Apache-2.0
param([switch]$SkipCore)
. "$PSScriptRoot\env94.ps1"
foreach($stem in 'hybrid77','planes89','leader','chain','speed83','planes','bank_solver82','coset93','local92','quad96','layout96','swaps92','pair96'){
 if($SkipCore -and ($stem -eq 'hybrid77')){continue}
 $arch=if($stem -eq 'planes89'){'-march=x86-64-v2'}else{'-march=native'}
 $dest=if($stem -eq 'bank_solver82'){'bank_solver82_v2'}else{$stem}
 & g++ -std=c++20 -O3 $arch -mstackrealign -shared -static -o "$dest.dll" "$stem.cpp"
 if($LASTEXITCODE -ne 0){throw "Compilation failed $stem"}
 Write-Output "Built $dest"
}
