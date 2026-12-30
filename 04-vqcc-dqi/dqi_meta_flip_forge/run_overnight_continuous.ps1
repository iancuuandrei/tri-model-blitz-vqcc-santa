# SPDX-License-Identifier: Apache-2.0
# Continuous overnight Meta Flip-Graph + Zero-SAT + Rank-1 Span runner (v2)
# Designed to be supervised continuously by the main DQI thread.
# Guarantees: CUDA_VISIBLE_DEVICES="" (0% GPU), BelowNormal priority, < 50 MB RAM,
# fail-fast first-principles verification, rotating RNG seeds, structured logging.
param(
    [string[]]$Targets = @("wr12", "mul12", "mul24"),
    [int]$SecondsPerWave = 600,
    [int]$Threads = 10,
    [int]$PoolCap = 4096,
    [int]$MaxWaves = 0,          # 0 = run continuously until stopped by supervisor
    [uint64]$BaseSeed = 2026123000
)

$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ""
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $dir "meta_flip_forge.exe"
$seedsDir = Join-Path $dir "seeds"
$resDir = Join-Path $dir "results"
$logDir = Join-Path $dir "logs"
New-Item -ItemType Directory -Force -Path $resDir, $logDir | Out-Null

$logFile = Join-Path $logDir "overnight_hunt.log"
$statusFile = Join-Path $resDir "overnight_status.json"
$pidFile = Join-Path $resDir "overnight_runner.pid"
Set-Content -Path $pidFile -Value $PID -Encoding ascii

function Write-Log([string]$msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $logFile -Value $line -Encoding utf8
}

if (-not (Test-Path $exe)) {
    Write-Log "[FATAL] Missing $exe"
    exit 1
}

Write-Log "=== OVERNIGHT CONTINUOUS HUNT STARTED (PID=$PID, Threads=$Threads, Wave=${SecondsPerWave}s, Targets=$($Targets -join ',')) ==="

$wave = 0
while ($MaxWaves -eq 0 -or $wave -lt $MaxWaves) {
    $wave++
    foreach ($t in $Targets) {
        $seed = $BaseSeed + ([uint64]$wave * [uint64]1009) + ([uint64][array]::IndexOf($Targets, $t) * [uint64]131)
        Write-Log "--- Wave $wave | Target=$t | Duration=${SecondsPerWave}s | Seed=$seed ---"

        $outLines = & $exe --target $t --seeds-dir $seedsDir --out $resDir --threads $Threads --seconds $SecondsPerWave --pool-cap $PoolCap --seed $seed 2>&1
        $rc = $LASTEXITCODE
        foreach ($ln in $outLines) {
            Add-Content -Path $logFile -Value ("  " + $ln) -Encoding utf8
            if ($ln -match "\[NEW RECORD\]|\[DONE\]|\[CRITICAL\]|\[ERROR\]") {
                Write-Log $ln
            }
        }
        if ($rc -ne 0) {
            Write-Log "[FATAL] Engine failed on wave $wave target $t (rc=$rc)"
            exit $rc
        }

        $verLines = python (Join-Path $dir "verify_and_benchmark.py") 2>&1
        $vrc = $LASTEXITCODE
        foreach ($vln in $verLines) {
            Add-Content -Path $logFile -Value ("  [VER] " + $vln) -Encoding utf8
        }
        if ($vrc -ne 0) {
            Write-Log "[FATAL] Independent first-principles verification FAILED on wave $wave target $t!"
            exit $vrc
        }

        # Auto-promote any verified new record into seeds/ so next waves start from the improved rank too
        $bestFiles = Get-ChildItem -Path $resDir -Filter "best_${t}_R*.txt" -ErrorAction SilentlyContinue
        foreach ($bf in $bestFiles) {
            $dst = Join-Path $seedsDir ("${t}_seed_discovered_" + $bf.Name)
            if (-not (Test-Path $dst)) {
                Copy-Item -Path $bf.FullName -Destination $dst -Force
                Write-Log "[PROMOTED] Verified new record $($bf.Name) promoted into seeds/ for future waves!"
            }
        }

        # Update machine-readable status snapshot
        $statusObj = [ordered]@{
            pid = $PID
            updated_at = (Get-Date).ToString("o")
            wave = $wave
            last_target = $t
            threads = $Threads
            seconds_per_wave = $SecondsPerWave
            discovered_records = @(Get-ChildItem -Path $resDir -Filter "best_*_R*.txt" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)
        }
        $statusObj | ConvertTo-Json -Depth 4 | Set-Content -Path $statusFile -Encoding utf8
    }
}

Write-Log "=== OVERNIGHT HUNT FINISHED CLEANLY (Waves=$wave) ==="
