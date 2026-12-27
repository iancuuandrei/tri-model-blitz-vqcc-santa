#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=3
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

W3=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave3
P1=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/prototype
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
KMB="$W3/qv2_neon_wave3_q889.kmb"

echo "=== WAVE 3 STEP 1: 6-Draw (614,400 shots) + Paired Same-Seed kickmix-engine v0.6.0 Verification (threads=3) ==="
$PY -u "$P1/verify_proto_6draws.py" --kmb "$KMB" --out "$W3/qv2_neon_wave3_q889_6draws.json"
echo "=== WAVE 3 6-DRAW COMPLETE ==="
