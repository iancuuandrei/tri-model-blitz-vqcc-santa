# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$target=Join-Path $PSScriptRoot 'receipts\final_nvidia_smi.txt'
if (Test-Path -LiteralPath $target) {throw 'Device receipt already present'}
$start=Get-Date
do {
    $usage=nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv,noheader,nounits -i 0
    Add-Content -LiteralPath 'receipts\exit_samples.csv' -Value $usage
    if ([int]$usage.Split(',')[-2] -eq 0) {
        $full=(nvidia-smi | Out-String)
        if ($full -match '\s0MiB\s+/' -and $full -match 'No running processes found') {
            Set-Content -LiteralPath $target -Encoding utf8 -Value $full
            Write-Output $usage
            exit 0
        }
    }
    Start-Sleep -Seconds 4
} while (((Get-Date)-$start).TotalMinutes -lt 12)
Write-Output 'GPU still occupied by other work. No action taken against external processes.'
exit 8
