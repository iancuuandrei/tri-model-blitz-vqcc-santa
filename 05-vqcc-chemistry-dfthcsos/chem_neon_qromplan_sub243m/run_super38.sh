#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200
ENC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m
cd "$WORK/src"
"$PY" -u "$WORK/src/super38.py" "$BASE/guarded.npz" "$ENC" "$WORK/super38_v2" 7 1 5 11 0
