#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
VQK=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
KICKMIX_DIR=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix
QHDL=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl.py

echo "=== PYTHON & SCIPY HIGHS & KICKMIX ==="
PYTHONPATH="$KICKMIX_DIR" "$PY" -c '
import sys, numpy, scipy, kickmix
from scipy.optimize import linprog
r = linprog([1.0], A_ub=[[-1.0]], b_ub=[-2.0], method="highs")
print("python:", sys.version.split()[0], "numpy:", numpy.__version__, "scipy:", scipy.__version__, "highs:", r.success, "kickmix:", kickmix.__file__)
'

echo "=== VQK CHECK ==="
"$VQK" --help 2>&1 | head -n 15 || true

echo "=== QHDL CHECK ==="
"$PY" "$QHDL" --help 2>&1 | head -n 15 || true

echo "=== MEMORY & CORES ==="
free -h
nproc
