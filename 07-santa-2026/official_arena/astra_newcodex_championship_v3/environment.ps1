$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = "$PSScriptRoot\target"
$env:CARGO_HOME = "$PSScriptRoot\.cargo"
$env:TEMP = "$PSScriptRoot\tmp"
$env:TMP=$env:TEMP
$env:TMPDIR=$env:TEMP
$env:RUSTFLAGS = '-C target-cpu=native'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CARGO_BUILD_JOBS='6'
$env:RAYON_NUM_THREADS='6'
New-Item -ItemType Directory -Force -Path $env:CARGO_HOME,$env:TEMP | Out-Null
$r=(Resolve-Path '..\..').Path
$ver="$r\target\release\elf-calc.exe"
$p="$r\data\official\puzzles.csv"
$w="$r\results\official\sub_official_superfusion_v2.csv"
$exe="$PSScriptRoot\target\release\championship.exe"
