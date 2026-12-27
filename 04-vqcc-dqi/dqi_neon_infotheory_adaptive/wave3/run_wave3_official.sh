#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=3
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

V=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py
W3=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave3
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
KMB="$W3/qv2_neon_wave3_q889.kmb"

SALT="${1:-}"
OUTNAME="${2:-official_verify_wave3_default.json}"

echo "=== Unmodified Official Google Verifier (salt='$SALT', --max-workers 1, <= 2.5 GiB RSS) ==="
if [ -z "$SALT" ]; then
  $PY "$V" "$KMB" --max-workers 1 > "$W3/$OUTNAME"
else
  $PY "$V" "$KMB" --salt "$SALT" --max-workers 1 > "$W3/$OUTNAME"
fi
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$W3/$OUTNAME"
echo "=== OFFICIAL SALT '$SALT' COMPLETE -> $OUTNAME ==="
