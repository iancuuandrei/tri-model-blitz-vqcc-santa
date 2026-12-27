$ErrorActionPreference='Stop'
$root=(Get-Location).Path
$env:CARGO_TARGET_DIR=Join-Path $root 'target'
$env:TEMP=Join-Path $root 'target\tmp'
$env:TMP=$env:TEMP
$env:CARGO_BUILD_JOBS='6'
$env:RAYON_NUM_THREADS='6'
$env:CARGO_HOME=Join-Path $root 'cargo-home'
$env:RUSTUP_HOME='D:\Caches\Rust\rustup'
$env:RUSTUP_AUTO_INSTALL='0'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PATH = "$env:RUSTUP_HOME\toolchains\1.94.1-x86_64-pc-windows-msvc\bin;$env:PATH"
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:CARGO_HOME | Out-Null

