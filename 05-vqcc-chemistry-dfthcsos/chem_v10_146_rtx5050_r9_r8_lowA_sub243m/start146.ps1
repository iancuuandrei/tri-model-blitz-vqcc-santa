# SPDX-License-Identifier: Apache-2.0
param([string]$Tag,[string]$Line)
. "$PSScriptRoot\env.ps1"
$proc=Start-Process -FilePath $py -ArgumentList "-u -B $Line" -PassThru -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "logs\$Tag.log" -RedirectStandardError "logs\$Tag.err"
$proc.Id | Set-Content "logs\$Tag.pid"
$proc.Id
