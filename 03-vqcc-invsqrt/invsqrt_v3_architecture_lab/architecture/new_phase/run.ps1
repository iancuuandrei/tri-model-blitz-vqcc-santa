param([string]$Python = "python")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
function Invoke-PhaseStudy([string]$ScriptName) {
    & $Python -B $ScriptName
    if ($LASTEXITCODE -ne 0) { throw "Failed $ScriptName" }
}
Invoke-PhaseStudy rank_screen.py
Invoke-PhaseStudy collect.py
Invoke-PhaseStudy dual.py
g++ -std=c++17 -O3 search.cpp -o search.exe
if ($LASTEXITCODE -ne 0) { throw 'Compiler failed' }
foreach ($Mode in @('dyadic','fitted')) {
    .\search.exe "$Mode.bin" | Set-Content -Encoding ascii -LiteralPath "$Mode.csv"
    if ($LASTEXITCODE -ne 0) { throw "Failed $Mode" }
}
Invoke-PhaseStudy budget.py
