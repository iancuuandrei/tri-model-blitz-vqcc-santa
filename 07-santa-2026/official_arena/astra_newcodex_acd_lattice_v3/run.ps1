$ErrorActionPreference = 'Stop'
if ((Get-Location).Path -ne $PSScriptRoot) { throw 'Run run.ps1 from its own directory' }
. .\env.ps1
if (!(Test-Path -LiteralPath "$env:CARGO_HOME\registry\index")) { . .\cache.ps1 }
cargo test --locked --offline --release --bin elf-lattice -j 6
if ($LASTEXITCODE -ne 0) { throw 'Rust tests failed' }
cargo build --locked --offline --release --bin elf-lattice -j 6
if ($LASTEXITCODE -ne 0) { throw 'Rust release build failed' }
& '.\target\release\elf-lattice.exe' --threads 6 --rounds 5
if ($LASTEXITCODE -ne 0) { throw 'Solver failed' }
& '.\audit.ps1' | Tee-Object -FilePath 'audit.log'
& '.\replay.ps1' | Tee-Object -FilePath 'replay.log'


