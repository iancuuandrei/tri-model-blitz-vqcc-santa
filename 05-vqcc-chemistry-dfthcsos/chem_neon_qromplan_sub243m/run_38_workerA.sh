#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
ENC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m
cd "$WORK/src"
"$PY" -u "$WORK/src/optimize_38_worker.py" "$WORK/coded_best_2250/factor.npz" "$WORK/uncoded_best" "$ENC" 16 5 0 5 7 11
