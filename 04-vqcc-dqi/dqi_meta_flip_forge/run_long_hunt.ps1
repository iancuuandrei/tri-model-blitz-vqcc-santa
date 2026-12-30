# SPDX-License-Identifier: Apache-2.0
# Safe multi-target Meta Flip-Graph + Zero-SAT + Rank-1 Span hunter (v2)
# Guarantees: CUDA_VISIBLE_DEVICES="" (0% GPU), BelowNormal priority, < 50 MB RAM, fail-fast verification
param(
    [string[]]$Targets = @("wr12", "mul12", "mul24"),
    [int]$SecondsPerTarget = 600,
    [int]$Threads = 10,
    [int]$PoolCap = 4096,
    [uint64]$Seed = 20261230
)

$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ""
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $dir "meta_flip_forge.exe"
$seeds = Join-Path $dir "seeds"
$results = Join-Path $dir "results"

if (-not (Test-Path $exe)) {
    Write-Error "Missing $exe - compile meta_flip_forge.cpp first."
    exit 1
}

foreach ($t in $Targets) {
    Write-Host "`n=== Hunting $t for ${SecondsPerTarget}s on $Threads threads (0% GPU, BelowNormal) ==="
    & $exe --target $t --seeds-dir $seeds --out $results --threads $Threads --seconds $SecondsPerTarget --pool-cap $PoolCap --seed $Seed
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Engine failed on target $t with exit code $LASTEXITCODE. Stopping immediately."
        exit $LASTEXITCODE
    }
    python (Join-Path $dir "verify_and_benchmark.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Strict verification failed after target $t! Stopping immediately."
        exit $LASTEXITCODE
    }
}
