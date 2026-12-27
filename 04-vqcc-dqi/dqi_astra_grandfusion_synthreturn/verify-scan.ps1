param([string]$Python,[string]$Data)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$prior=Get-Process -Id 26160 -ErrorAction SilentlyContinue
if($prior -and $prior.ProcessName -eq 'python'){Wait-Process -InputObject $prior}
$first=Get-Content 'src\receipts\9fd0a981f12b8a6b\official.json' -Raw | ConvertFrom-Json
if($first.verified_shots -ne 307200){throw 'first verification incomplete'}
$screen=Get-Content 'second\receipts\2c100925857547f0\engine.json' -Raw | ConvertFrom-Json
if($screen.verified_shots -ne 512000 -or $screen.value_errors -ne 0 -or $screen.phase_errors -ne 0){throw 'engine qualification incomplete'}
Set-Location 'second'
& $Python -uB qualify.py --threads 2 --official $Data --wsl-python /mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python --action official --cpus '20,22'
if($LASTEXITCODE){throw 'second official verifier'}
