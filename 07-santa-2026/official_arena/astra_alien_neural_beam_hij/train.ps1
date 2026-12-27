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
& cargo build --release --offline --locked --jobs 6
if ($LASTEXITCODE) {throw 'Build failed'}
$exe = '.\target\release\alien.exe'
function Invoke-AlienStage([string]$Artifact, [string[]]$Arguments) {
    if (!$Resume -or !(Test-Path -LiteralPath $Artifact)) {
        & $exe @Arguments --threads 6 --out $Artifact 2>&1 | Tee-Object -FilePath "$Artifact.run.log"
        if ($LASTEXITCODE) {throw "Solver failed at $Artifact"}
    }
    if ($Artifact.EndsWith('.csv')) {
        & ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission $Artifact
        if ($LASTEXITCODE) {throw "Verification failed at $Artifact"}
    }
}
Invoke-AlienStage 'repair.csv' @('repair','--level','1','--rounds','2')
Invoke-AlienStage 'warm.csv' @('repair','--level','2','--rounds','2','--base','repair.csv')
Invoke-AlienStage 'model1.txt' @('train','--base','warm.csv','--bank','72','--holdout','5')
Invoke-AlienStage 'beam1.csv' @('solve','--base','warm.csv','--model','model1.txt','--wide','0','--width','5','--scan','4','--bank','62','--rounds','1')
Invoke-AlienStage 'model2.txt' @('train','--base','beam1.csv','--prior','model1.txt','--bank','76','--holdout','5')
Invoke-AlienStage 'beam2.csv' @('solve','--base','beam1.csv','--model','model2.txt','--wide','0','--seed','807','--width','7','--scan','2','--bank','67','--rounds','2')
Invoke-AlienStage 'wide.csv' @('solve','--base','beam2.csv','--model','model2.txt','--seed','1097','--width','6','--scan','2','--bank','62','--rounds','1')
