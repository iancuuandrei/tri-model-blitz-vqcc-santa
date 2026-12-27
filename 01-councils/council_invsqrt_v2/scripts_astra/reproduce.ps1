[CmdletBinding()]
param([string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',[switch]$VerifyOnly)
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $wheel = Join-Path $PSScriptRoot 'kickmix-1.0.0-cp313-cp313-win_amd64.whl'
    $expected='d5ac9b393f1227011c08307063962221f0fa6b4165f9ecf09d0d2d7c39db73b2'
    if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne $expected) { throw 'Wheel SHA-256 mismatch.' }
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '_km'))) {
        & $Python -B -m zipfile -e $wheel _km
        if ($LASTEXITCODE -ne 0) {throw 'Failed to unpack the verified wheel.'}
    }
    if (-not $VerifyOnly) {
        foreach ($scriptName in @('native','reflection','decoder','full_decoder','sparse','mbu','care','lift','asymmetric','pebbles','inverse','special','factor','cuts','lowtag','backward','account')) {
            Write-Output "Running $scriptName"
            & $Python -B "$scriptName.py"
            if ($LASTEXITCODE -ne 0) { throw "Failed in $scriptName" }
        }
    }
    & $Python -B receipts.py
    if ($LASTEXITCODE -ne 0) { throw 'Receipt verification failed.' }
} finally {
    Pop-Location
}
