# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PSScriptRoot 'tmp'
$supervisor=Join-Path $PSScriptRoot 'supervisor.py'
if ((Test-Path -LiteralPath (Join-Path $PSScriptRoot 'STOP')) -or [DateTimeOffset]::Now -ge [DateTimeOffset]::Parse('2026-12-30T08:00:00+02:00')) {throw 'Closed'}
$related=Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and ($_.Name -eq 'meta_flip_forge.exe' -or ($_.Name -in @('python.exe','pythonw.exe','pwsh.exe','powershell.exe') -and $_.CommandLine -match 'run_overnight_continuous.ps1|meta_flip_37[\\/]supervisor.py') -or ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($PSScriptRoot+'\'))) }
if ($related){$related|Select-Object ProcessId,Name,CreationDate;throw 'Potential duplicate, inspect before launching'}
$epoch=[DateTimeOffset]::Now.ToUnixTimeMilliseconds()
$sub=Start-Process -FilePath (Get-Command python.exe).Source -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -ArgumentList @('-I','-B',('"{0}"' -f $supervisor)) -RedirectStandardOutput (Join-Path $PSScriptRoot "logs\out_$epoch.log") -RedirectStandardError (Join-Path $PSScriptRoot "logs\err_$epoch.log") -PassThru
Start-Sleep -Seconds 3
if($sub.HasExited){Get-Content -LiteralPath (Join-Path $PSScriptRoot "logs\err_$epoch.log");throw 'Supervisor ended'}
Get-Content -LiteralPath (Join-Path $PSScriptRoot 'results\overnight_status.json')
