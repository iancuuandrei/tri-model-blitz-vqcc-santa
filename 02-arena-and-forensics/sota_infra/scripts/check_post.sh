#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
echo "=== WSL MEM & UPTIME ==="
uptime
free -h
echo "=== GPU_VENV CHECK ==="
GPU_PY="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/gpu_venv/bin/python"
uv pip list --python "$GPU_PY" 2>&1 | head -n 40 || true
echo "=== QROM-PLAN --help ==="
/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/qrom-plan --help 2>&1 || true
