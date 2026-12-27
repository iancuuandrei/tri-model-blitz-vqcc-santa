$ErrorActionPreference = 'Stop'
$infra = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra'
$venv = "$infra\win_gpu_venv"
$env:UV_CACHE_DIR = "$infra\cache\uv_win"
$env:TMP = "$infra\tmp"
$env:TEMP = "$infra\tmp"

Write-Output "=== Installing PyTorch CUDA 12.8 (Blackwell sm_120) from download.pytorch.org/whl/cu128 ==="
uv pip install --python "$venv\Scripts\python.exe" --reinstall --no-deps --index-url https://download.pytorch.org/whl/cu128 torch

Write-Output "=== Running RTX 5050 CUDA + Z3 + OR-Tools + HiGHS + PySAT verification ==="
& "$venv\Scripts\python.exe" "$infra\scripts\test_gpu_solvers.py"
