[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
    $env:CARGO_HOME = Join-Path $PSScriptRoot 'cargo-home'
    $env:CARGO_BUILD_JOBS = '8'
    $env:RAYON_NUM_THREADS = '8'
    $env:TMP = $env:TEMP = $PSScriptRoot
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $stages = Get-Content -LiteralPath .\stages.txt | Where-Object { $_ -match '^[a-z0-9_]+ ' }
    $prev = ''
    if (-not $VerifyOnly) {
        cargo test --release --locked --offline -- --test-threads=8 *> tests.log
        if ($LASTEXITCODE -ne 0) { throw 'Tests failed. Inspect tests.log' }
        cargo build --release --locked --offline *> release.log
        if ($LASTEXITCODE -ne 0) { throw 'Build failed. Inspect release.log' }
    }
    foreach ($line in $stages) {
        $name, $mode, $rounds, $width, $seed, $extra = $line -split '\s+'
        if (-not $VerifyOnly) {
            $arguments = @('--name',$name,'--mode',$mode,'--rounds',$rounds,'--width',$width,'--seed',$seed,'--threads','8')
            if ($prev) { $arguments += @('--from',$prev) }
            if ($extra) { $arguments += $extra }
            & .\target\release\grand-hybrid-v4.exe @arguments *> "$name.log"
            if ($LASTEXITCODE -ne 0) { throw "Stage $name failed. Inspect $name.log" }
            Get-Content -LiteralPath "$name.log" -Tail 1
        }
        $prev = $name
    }
    python -B .\certify.py $prev
    if ($LASTEXITCODE -ne 0) { throw 'Audit failed.' }
}
finally {
    Pop-Location
}

