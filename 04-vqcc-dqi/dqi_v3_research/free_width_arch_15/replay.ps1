# SPDX-License-Identifier: Apache-2.0
# CPU-only deterministic replay on the designated Windows workspace.
[CmdletBinding()]
param([switch]$Full,[switch]$Members,[switch]$CheckOnly)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$ErrorActionPreference='Stop'
$here=(Resolve-Path -LiteralPath $PSScriptRoot).Path
if ($here -ne 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_15') { throw 'Use the designated workspace.' }
if ($CheckOnly -and ($Members -or $Full)) { throw 'CheckOnly excludes running experiments.' }
$env:TEMP=$env:TMP=Join-Path $here 'tmp'
function Invoke-QuotientStudy {
    param([string]$Name,[string[]]$Arguments=@())
    & python -I -B guard.py "chair/$Name.py" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $Name $Arguments" }
}
function Test-QuotientManifest {
    $n=0
    foreach($row in Get-Content -LiteralPath 'RESEARCH.sha256') {
        if ($row -notmatch '^([a-f0-9]{64})  ([a-z0-9_.\-/]+)$'){throw "Invalid entry $row"}
        $h=$Matches[1]
        $item=[IO.Path]::GetFullPath([IO.Path]::Combine($here,$Matches[2]))
        if (-not $item.StartsWith($here+'\',[StringComparison]::OrdinalIgnoreCase)) { throw $item }
        if ([IO.Path]::GetExtension($item) -in '.kmb','.kmx') { throw $item }
        if ((Get-FileHash -LiteralPath $item -Algorithm SHA256).Hash -ne $h) { throw "Checksum mismatch $item" }
        $n++
    }
    Write-Output "VERIFIED checksums $n"
}
Push-Location -LiteralPath $here
try {
    Test-QuotientManifest
    if(-not (Test-Path -LiteralPath $env:TEMP)) {New-Item -ItemType Directory -Path $env:TEMP|Out-Null}
    if (-not $CheckOnly) {
        if ($Full -or $Members) {
            foreach($test in (Get-Content 'RESULTS.json' -Raw | ConvertFrom-Json).VERIFIED.receipts.PSObject.Properties.Name){
                $mapping=@{'joint_weighted'='joint_compact';'grid_weighted'='joint_grid';'narrow_weighted'='joint_narrow'}
                if ($mapping.ContainsKey($test)) {
                    Invoke-QuotientStudy $mapping[$test] @('--replay','--weighted')
                } else {
                    Invoke-QuotientStudy $test @('--replay')
                }
            }
        } else {
            Invoke-QuotientStudy 'paths' @('--fast')
            Invoke-QuotientStudy 'two_words' @('--fast')
        }
    }
    Invoke-QuotientStudy 'consolidate' @('--verify')
    if ($Members) {
        $roster=(Get-Content 'RESULTS.json' -Raw | ConvertFrom-Json).replayed.PSObject.Properties.Name
        foreach ($member in $roster) { Invoke-QuotientStudy 'member_replay' @($member) }
    }
    Test-QuotientManifest
} finally {
    Pop-Location
}
