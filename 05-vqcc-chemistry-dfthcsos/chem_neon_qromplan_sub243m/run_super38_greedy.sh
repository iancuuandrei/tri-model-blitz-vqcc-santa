#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
ENC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m
cd "$WORK/src"
# First optimize k=0 and k=1 on coded_super_v2/factor.npz (existing covers valid!), then fresh covers for k=5,7,11!
"$PY" -u "$WORK/src/super38_greedy.py" "$WORK/coded_super_v2/factor.npz" "$ENC" "$WORK/super38_v4" existing 0 1
"$PY" -u "$WORK/src/super38_greedy.py" "$WORK/coded_super_v2/factor.npz" "$ENC" "$WORK/super38_v4" fresh 5 7 11
