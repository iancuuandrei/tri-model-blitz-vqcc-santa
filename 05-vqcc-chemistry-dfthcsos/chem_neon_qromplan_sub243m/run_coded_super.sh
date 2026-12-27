#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200
cd "$WORK/src"
"$PY" -u "$WORK/src/holes_super.py" "$BASE/guarded.npz" "$WORK/coded_super_v2" 202
