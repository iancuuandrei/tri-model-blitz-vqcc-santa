param([switch]$Resume)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:CARGO_HOME = Join-Path $PWD '.cargo'
$env:TEMP = Join-Path $PWD 'tmp'
$env:TMP = $env:TEMP
$env:RUSTUP_AUTO_INSTALL = '0'
$env:RAYON_NUM_THREADS = '6'
New-Item -ItemType Directory -Force $env:TEMP,$env:CARGO_HOME | Out-Null
& .\train.ps1 -Resume:$Resume
$exe = Join-Path $PWD 'target\release\alien.exe'
function Invoke-VerifiedStage([string]$Artifact, [string[]]$Arguments) {
    if (!$Resume -or !(Test-Path -LiteralPath $Artifact)) {
        & $exe @Arguments --threads 6 --out $Artifact 2>&1 | Tee-Object -FilePath "$Artifact.run.log"
        if ($LASTEXITCODE) {throw "Solver failed at $Artifact"}
    }
    & ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission $Artifact
    if ($LASTEXITCODE) {throw "Verification failed at $Artifact"}
}
if (!$Resume -or !(Test-Path -LiteralPath 'study_sequential.csv')) {& .\study.ps1}
Invoke-VerifiedStage 'portfolio.csv' @('merge','--base','wide.csv','--files','study_full.csv,study_log.csv,study_memoryless.csv,study_sequential.csv')
Invoke-VerifiedStage 'logpass.csv' @('solve','--base','portfolio.csv','--model','log','--memory','0','--width','6','--bank','54','--rounds','2','--scan','6','--seed','2627')
Invoke-VerifiedStage 'polished.csv' @('repair','--base','logpass.csv','--level','1','--rounds','1')
if (!$Resume -or !(Test-Path -LiteralPath 'follow_mixed.csv')) {& .\followup.ps1}
Invoke-VerifiedStage 'combined.csv' @('merge','--base','polished.csv','--files','follow_log.csv,follow_probe.csv,follow_mixed.csv')
Invoke-VerifiedStage 'extra.csv' @('solve','--base','combined.csv','--model','log','--memory','0','--lookahead','1','--width','6','--bank','60','--rounds','2','--scan','5','--seed','4877')
Invoke-VerifiedStage 'prejump.csv' @('repair','--base','extra.csv','--level','1','--rounds','1')
Invoke-VerifiedStage 'jumps.csv' @('solve','--base','prejump.csv','--model','model2.txt','--lookahead','1','--multi','1','--memory','1','--rounds','4','--bank','48','--width','4','--scan','7','--goals','14','--seed','3397')
Invoke-VerifiedStage 'submission_alien_neural_hij.csv' @('repair','--base','jumps.csv','--level','0','--rounds','2')
& $exe bench --base warm.csv --threads 6 --bank 64 | Tee-Object -FilePath 'timing.json'
if ($LASTEXITCODE) {throw 'Feature benchmark failed'}
& .\certify.ps1
