#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

V=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py
W2=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
KMB="$W2/qv2_neon_wave2_q889.kmb"

echo "=== OFFICIAL GOOGLE VERIFIER SALT #3: dqi_draw_2 (--max-workers 1, <= 2.5 GiB RSS) ==="
$PY "$V" "$KMB" --salt dqi_draw_2 --max-workers 1 > "$W2/official_verify_wave2_draw2.json"
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$W2/official_verify_wave2_draw2.json"
echo "=== DONE SALT #3 ==="
