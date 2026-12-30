# SPDX-License-Identifier: Apache-2.0
# Collect a process and scratch inventory once all build and WSL commands have returned.
$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath $PSScriptRoot
$log = Join-Path $PSScriptRoot 'verify_logs'
$preflight = Get-Content -Raw -LiteralPath (Join-Path $log 'preflight.json') | ConvertFrom-Json
$summary = Get-Content -Raw -LiteralPath (Join-Path $log 'summary.json') | ConvertFrom-Json
if ($summary.official_passes -ne 3) {throw 'Finish the serial runs first'}
$recorded = @($preflight.windows.recorded_pids)
$matchesById = @(Get-Process -Id $recorded -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,StartTime)
$workspaceTag = Split-Path -Leaf $PSScriptRoot
$related = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='g++.exe' OR Name='cc1plus.exe' OR Name='wsl.exe'" | Where-Object { $_.CommandLine -like "*$workspaceTag*" -or $_.CommandLine -match '(leaders89|followers89|tune89|scale89|audit_zip89|run_wsl_certify89)\.(py|sh)\b' } | Select-Object ProcessId,Name)
$linux = @"
import os,sys,json
from pathlib import Path
out=[]
for d in Path('/proc').iterdir():
    if not d.name.isdigit() or int(d.name)==os.getpid():continue
    try:
        args=(d/'cmdline').read_bytes().split(b'\0')
        if not any(path.endswith((b'/verify.py',b'run_wsl_certify89.sh')) for path in args):continue
        if any(sys.argv[1].encode() in arg for arg in args) or sys.argv[1] in os.readlink(d/'cwd'):
            out.append(int(d.name))
    except (OSError,ValueError):pass
print(json.dumps(out))
"@
$ids = wsl.exe -d Ubuntu --exec env CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 0,1 python3 -I -B -c $linux "$workspaceTag"
if($LASTEXITCODE -ne 0 -or $ids -ne '[]') {throw "WSL match or inventory error $ids"}
$dirs = @(Get-ChildItem -LiteralPath $PSScriptRoot -Force -Directory -Recurse | Where-Object { $_.Name -notin @('src','inputs','release','verify_logs') })
$files = @(Get-ChildItem -LiteralPath $PSScriptRoot -File -Force -Recurse | Where-Object { $_.Name -match '\.(dll|o|obj|pyc|tmp|part|exe|so|temp|bak)$|^\.tmp' })
if($related.Count -or $dirs.Count -or $files.Count) {throw "Unexpected worker or scratch remnants $related $dirs $files"}
$receipt=[ordered]@{
  status='PASS'
  completed_utc=[DateTime]::UtcNow.ToString('o')
  recorded_windows_pids=$recorded
  pid_reuse_or_still_live=$matchesById
  matching_windows_workers=$related
  matching_wsl_verifiers=@()
  all_commands_returned=$true
  lingering_workers=0
  unexpected_directories=$dirs.Count
  scratch_files=$files.Count
  gpu_jobs_started=0
  uploads=0
  cuda_visible_devices=$env:CUDA_VISIBLE_DEVICES
  scope='Astra 89 workers only. Other workspaces and system GPU use are out of scope.'
}
$file=Join-Path $log 'cleanup.json'
if (Test-Path -LiteralPath $file) {throw 'Cleanup receipt already exists'}
[IO.File]::WriteAllText($file,($receipt | ConvertTo-Json -Depth 6) + [char]10)
$receipt | ConvertTo-Json -Depth 6
