$ErrorActionPreference='Stop'
$env:TMP=$env:TEMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
foreach($name in @("intervals","proof","kernel")){
  & g++.exe -std=c++20 -O3 -march=native "$name.cpp" -o "$name.exe"
  if($LASTEXITCODE){throw "Compilation failed $name"}
}
& .\intervals.exe
if($LASTEXITCODE){throw "screen failed"}
Get-Content intervals.csv -TotalCount 20
