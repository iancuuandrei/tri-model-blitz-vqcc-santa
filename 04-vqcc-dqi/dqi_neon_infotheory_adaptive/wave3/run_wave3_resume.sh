#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=2
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

echo "=== RESUMING WAVE 3 POST-PASS FROM /tmp/dqi_neon_wave3/build/dqi.kmx ==="
/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python \
  /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave3/build_qv2_neon_wave3_q889.py \
  --resume-postpass \
  --out /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave3/qv2_neon_wave3_q889.kmb

rm -rf /tmp/dqi_neon_wave3
echo "=== WAVE 3 POST-PASS COMPLETE & /tmp CLEANED ==="
