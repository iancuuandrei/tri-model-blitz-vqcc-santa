param([switch] $Rebuild, [switch] $CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
$env:RUSTFLAGS = '-C target-cpu=native'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$official = Join-Path $root 'data\official\puzzles.csv'
$practice = Join-Path $root 'data\official\practice_puzzles.csv'
$ref = Join-Path $root 'target\release\elf-calc.exe'
function Invoke-VerifiedRun {
    param([string] $Exe, [string] $InputCsv, [string] $OutputCsv, [string[]] $Options)
    & $Exe --input $InputCsv --out $OutputCsv --threads 16 @Options
    if ($LASTEXITCODE -ne 0) { throw "Solver failed for $OutputCsv" }
    & $ref verify --input $InputCsv --submission $OutputCsv
    if ($LASTEXITCODE -ne 0) { throw "Invalid output $OutputCsv" }
}
if ($CheckOnly) {
    & $ref verify --input $official --submission submission_official_astra_b.csv
    if ($LASTEXITCODE -ne 0) { throw 'Official verification failed' }
    & $ref verify --input $practice --submission submission_practice_astra_b.csv
    if ($LASTEXITCODE -ne 0) { throw 'Practice verification failed' }
    python audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Independent replay failed' }
    return
}
$exe = @('', '.\v1.exe', '.\v2.exe', '.\v3.exe', '.\v4.exe')
if ($Rebuild) {
    foreach ($v in 1..3) {
        cargo build --offline --release --manifest-path ".\v$v-src\Cargo.toml"
        if ($LASTEXITCODE -ne 0) { throw "Cannot build v$v" }
        $exe[$v] = ".\target\release\astra-b-v$v.exe"
    }
    cargo build --release --offline
    if ($LASTEXITCODE -ne 0) { throw 'Cannot build current release' }
    $exe[4] = '.\target\release\astra-official-b.exe'
}
$run = Join-Path $PSScriptRoot ('replay-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $run | Out-Null
$a = Join-Path $run 'official-v1.csv'
$b = Join-Path $run 'wide.csv'
$c = Join-Path $run 'varied.csv'
$d = Join-Path $run 'opt2.csv'
$e = Join-Path $run 'opt3.csv'
$f = Join-Path $run 'opt4.csv'
Invoke-VerifiedRun $exe[1] $official $a @('--warm','seed.csv','--rounds','1','--cap','44','--width','2')
Invoke-VerifiedRun $exe[1] $official $b @('--warm',$a,'--rounds','1','--cap','44','--width','6')
Invoke-VerifiedRun $exe[1] $official $c @('--warm',$b,'--rounds','3','--cap','42','--width','2','--seed','1617')
Invoke-VerifiedRun $exe[2] $official $d @('--warm',$c,'--other','seed.csv','--rounds','0','--cap','44','--opt','3','--width','6')
Invoke-VerifiedRun $exe[3] $official $e @('--warm',$d,'--other',$b,'--first','5','--rounds','1','--opt','2','--width','5','--cap','44','--seed','7823')
Invoke-VerifiedRun $exe[4] $official $f @('--warm',$e,'--other',$d,'--first','7','--rounds','1','--opt','2','--width','6','--cap','44','--seed','23733')
$g = Join-Path $run 'opt5.csv'
Invoke-VerifiedRun $exe[4] $official $g @('--warm',$f,'--other',$e,'--first','8','--rounds','1','--opt','1','--width','8','--cap','44','--seed','329334')
$p1 = Join-Path $run 'practice-v1.csv'
$p2 = Join-Path $run 'practice-v2.csv'
$p3 = Join-Path $run 'practice-v3.csv'
$p4 = Join-Path $run 'practice-v4.csv'
Invoke-VerifiedRun $exe[1] $practice $p1 @('--rounds','1','--cap','44','--width','2')
Invoke-VerifiedRun $exe[2] $practice $p2 @('--warm',$p1,'--rounds','0','--opt','2','--width','4')
Invoke-VerifiedRun $exe[3] $practice $p3 @('--warm',$p2,'--other',$p1,'--first','5','--rounds','2','--opt','2','--width','5','--cap','44')
Invoke-VerifiedRun $exe[4] $practice $p4 @('--warm',$p3,'--other',$p2,'--first','7','--rounds','2','--opt','2','--width','6','--cap','44')
python audit.py --scored $g --practice $p4 --report (Join-Path $run 'results.json')
if ($LASTEXITCODE -ne 0) { throw 'Independent replay failed' }
