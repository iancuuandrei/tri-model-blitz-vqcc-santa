param([string]$Exe = ".\target\release\alien.exe")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:CARGO_HOME = Join-Path $PWD '.cargo'
$env:TEMP = Join-Path $PWD 'tmp'
$env:TMP = $env:TEMP
foreach ($case in @('log','probe','mixed')) {
    $model = if ($case -eq 'mixed') { 'model2.txt' } else { 'log' }
    $probe = if ($case -eq 'log') { 0 } else { 1 }
    $file = "follow_$case.csv"
    & $Exe solve --base warm.csv --threads 6 --bank 54 --rounds 2 --width 4 --scan 6 --stride 5 --seed 9751 --goals 18 --wide 1 --multi 1 --memory 0 --model $model --lookahead $probe --out $file 2>&1 | Tee-Object -FilePath "follow_$case.log"
    if ($LASTEXITCODE) {throw "Solver failed for $case"}
    & ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission $file | Tee-Object -FilePath "verify_follow_$case.log"
    if ($LASTEXITCODE) {throw "Verifier failed for $case"}
}
