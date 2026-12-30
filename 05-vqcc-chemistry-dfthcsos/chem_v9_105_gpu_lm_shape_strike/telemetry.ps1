# SPDX-License-Identifier: Apache-2.0
Set-Location -LiteralPath $PSScriptRoot
$ErrorActionPreference='Stop'
while (!(Test-Path .\telemetry.stop)) {
    $sample = nvidia-smi --query-gpu=timestamp,memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits
    Add-Content -LiteralPath .\gpu.csv -Value $sample
    Start-Sleep -Seconds 10
}

