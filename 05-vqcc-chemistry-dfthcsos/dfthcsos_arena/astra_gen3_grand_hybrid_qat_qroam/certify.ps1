# SPDX-License-Identifier: Apache-2.0
# Run in PowerShell 7.4+ with a fresh destination name.
param([Parameter(Mandatory)][string]$InputFile,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Name)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:TEMP=$PSScriptRoot
$env:TMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
if (Test-Path -LiteralPath $Name) { throw 'Output exists' }
New-Item -ItemType Directory -Force -Path runs | Out-Null
wsl.exe --exec bash run.sh paired.py $InputFile $Name *> "runs/$Name.log"
if ($LASTEXITCODE -ne 0) { throw "Build or all-address audit failed. See runs/$Name.log" }
Get-Content "runs/$Name.log" -Tail 3
python -B archive.py $Name "$Name.zip" "verify_$Name"
if ($LASTEXITCODE -ne 0) { throw 'Archive or extracted file comparison failed' }
wsl.exe --exec bash run.sh score "verify_$Name" > "$Name.raw.json" 2> "runs/verify_$Name.stderr"
if ($LASTEXITCODE -ne 0) { throw "Verification failed. See $Name.raw.json" }
Get-Content "$Name.raw.json"
