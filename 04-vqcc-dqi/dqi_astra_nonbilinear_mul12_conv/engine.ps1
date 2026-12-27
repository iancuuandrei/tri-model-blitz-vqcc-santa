# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo=Join-Path $PSScriptRoot '..\..\..\00-alphaevolve-arena\research\sota_repos\manwithacat-kickmix-engine'
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:PYO3_PYTHON=(Resolve-Path '..\..\..\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe').Path
$env:CARGO_TARGET_DIR=Join-Path $PSScriptRoot 'native-target'
$env:RUSTFLAGS='-C target-cpu=native'
$env:CARGO_BUILD_JOBS='2'
$env:CARGO_PROFILE_RELEASE_LTO='thin'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS='4'
cargo build --manifest-path "$repo\Cargo.toml" --lib --release --frozen
if($LASTEXITCODE){throw 'native Rust engine did not compile'}
if(!(Test-Path .\kickmix_engine)){New-Item .\kickmix_engine -ItemType Directory | Out-Null}
Copy-Item -Path "$repo\python\kickmix_engine\*.py" -Destination .\kickmix_engine
Copy-Item -LiteralPath .\native-target\release\_engine.dll -Destination .\kickmix_engine\_engine.pyd
& $env:PYO3_PYTHON -B -c "import kickmix_engine as k;print(k.__version__,k.kernel_info())"
