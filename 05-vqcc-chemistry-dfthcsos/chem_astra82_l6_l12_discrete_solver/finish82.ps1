# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$py='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$workers=@(Get-CimInstance Win32_Process -Filter "name='python.exe' OR name='pythonw.exe'" | Where-Object { $_.CommandLine -match '(?:^|[\\ /])(audit82|emit82|scale12|scale22|limit82|finalpass82|limit_audit82|score82|pair82|stable82|residual82|ladder82|rematch82|tests82|pilot82|experiment82|structured82|static82|chain82|polish82|extend_audit82|build82)\.py(?:\s|$)' } | Select-Object ProcessId,ParentProcessId,Name)
if ($workers.Count) { throw 'Solver workers still running' }
[ordered]@{ checked_utc=[DateTime]::UtcNow.ToString('o'); matching_python_workers=$workers; count=$workers.Count; scope='Native experiment script command lines. All solver and compilation sessions completed.' } | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 -LiteralPath 'results/workers_stopped.json'
& $py -B -c "import zipfile,pathlib; files=['bank_solver82.py','bank_solver82.cpp','bank_solver82_v2.dll','build82.py','LICENSE','NOTICE','REPLAY.md']; z=zipfile.ZipFile('bank_solver82.zip','w',zipfile.ZIP_DEFLATED); [z.write(n) for n in files]; z.close(); z=zipfile.ZipFile('bank_solver82.zip'); assert z.testzip() is None and all(z.read(n)==pathlib.Path(n).read_bytes() for n in files); z.close()"
if($LASTEXITCODE -ne 0){throw 'Package mismatch'}
& $py -B seal82.py
if($LASTEXITCODE -ne 0){throw 'Seal failed'}
if((Get-FileHash -LiteralPath 'audit.json' -Algorithm SHA256).Hash -ne (Get-Content 'audit.sha256').Split(' ')[0]){throw 'SHA mismatch'}
