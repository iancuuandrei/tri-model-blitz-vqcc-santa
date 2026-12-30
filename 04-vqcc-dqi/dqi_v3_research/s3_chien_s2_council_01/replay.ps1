# SPDX-License-Identifier: Apache-2.0
# Run from PowerShell 7 under Windows. Never generates a competition circuit.
[CmdletBinding()]
param([switch]$Full,[switch]$CheckOnly,[switch]$Members)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
if ($CheckOnly -and ($Full -or $Members)) { throw 'CheckOnly excludes running experiments.' }
$here = (Resolve-Path -LiteralPath $PSScriptRoot).Path
if ($here -ne 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\s3_chien_s2_council_01') { throw 'Use the designated council directory.' }
$env:TEMP=$env:TMP=Join-Path $here 'tmp'
$env:DQI_SC1_REPLAY='1'
function Invoke-CouncilCheck {
    param([string]$File, [string[]]$Options = @())
    & python -I -B guard.py "chair/$File.py" @Options
    if ($LASTEXITCODE -ne 0) { throw "Failed isolated test $File $Options" }
}
function Test-CouncilDigest {
    $proof=Join-Path $here 'RESEARCH.sha256'
    if (-not (Test-Path -LiteralPath $proof)) { throw 'The frozen council manifest is missing.' }
    $n=0
    foreach ($row in Get-Content -LiteralPath $proof) {
        if ($row -notmatch '^([a-f0-9]{64})  ([a-z0-9_.\-/]+)$') { throw "Invalid entry $row" }
        $wanted=$Matches[1]
        $item=[IO.Path]::GetFullPath([IO.Path]::Combine($here,$Matches[2]))
        if (-not $item.StartsWith($here+'\',[StringComparison]::OrdinalIgnoreCase)) { throw $item }
        if ([IO.Path]::GetExtension($item) -in '.kmb','.kmx') { throw $item }
        if ((Get-FileHash -LiteralPath $item -Algorithm SHA256).Hash -ne $wanted) { throw "Checksum mismatch $item" }
        $n++
    }
    Write-Output "VERIFIED council checksums $n"
}
Push-Location -LiteralPath $here
try {
    Test-CouncilDigest
    if (-not (Test-Path -LiteralPath $env:TEMP)) { New-Item -ItemType Directory -Path $env:TEMP | Out-Null }
    Invoke-CouncilCheck 'fixtures76' @('--audit')
    if (-not $CheckOnly) {
        Invoke-CouncilCheck 'lift_test'
        Invoke-CouncilCheck 'trace_width'
        if ($Full -or $Members) {
            foreach ($name in 'fixtures76','native76','cross_move','bridge1','verify_lowered','trace_route','jet_signs') {
                Invoke-CouncilCheck $name
            }
        } else {
            Invoke-CouncilCheck 'verify_lowered' @('--fast')
        }
    }
    if ($Members) {
        $roster=(Get-Content 'RESULTS.json' -Raw | ConvertFrom-Json).VERIFIED.members.psobject.Properties.Name
        foreach ($member in $roster) { Invoke-CouncilCheck 'member_replay' @($member) }
        Invoke-CouncilCheck 'replay_record'
    }
    Invoke-CouncilCheck 'consolidate' @('--verify')
    Test-CouncilDigest
} finally {
    Pop-Location
}
