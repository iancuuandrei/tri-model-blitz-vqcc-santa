param([string]$Exe = ".\target\release\alien.exe")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:CARGO_HOME = Join-Path $PWD '.cargo'
$env:TEMP = Join-Path $PWD 'tmp'
$env:TMP = $env:TEMP
$common = @('solve','--base','warm.csv','--threads','6','--bank','52','--rounds','4','--width','4',
            '--scan','6','--stride','5','--seed','591','--goals','16','--wide','1')
foreach ($case in @('full','log','memoryless','sequential')) {
    $model = if ($case -eq 'log') { 'log' } else { 'model2.txt' }
    $memory = if ($case -eq 'memoryless') { 0 } else { 1 }
    $multi = if ($case -eq 'sequential') { 0 } else { 1 }
    $file = "study_$case.csv"
    & $Exe @common --memory $memory --multi $multi --model $model --out $file 2>&1 | Tee-Object -FilePath "study_$case.log"
    if ($LASTEXITCODE) {throw "Solver failed for $case"}
    & ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission $file | Tee-Object -FilePath "verify_study_$case.log"
    if ($LASTEXITCODE) {throw "Verifier failed for $case"}
}
