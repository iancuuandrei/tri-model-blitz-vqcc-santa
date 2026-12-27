#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=3
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

V=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py
W2=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2
P1=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/prototype
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
KMB="$W2/qv2_neon_wave2_q889.kmb"

echo "=== STEP 1: 6-Draw (614,400 shots) + Paired Same-Seed kickmix-engine v0.6.0 Verification (threads=3) ==="
$PY -u "$P1/verify_proto_6draws.py" --kmb "$KMB" --out "$W2/qv2_neon_wave2_q889_6draws.json"

echo "=== STEP 2: Unmodified Official Google Verifier (default salt, --max-workers 1, <= 2.5 GiB RSS) ==="
$PY "$V" "$KMB" --max-workers 1 > "$W2/official_verify_wave2_default.json"
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$W2/official_verify_wave2_default.json"

echo "=== STEP 3: Unmodified Official Google Verifier (salt=dqi_draw_1, --max-workers 1, <= 2.5 GiB RSS) ==="
$PY "$V" "$KMB" --salt dqi_draw_1 --max-workers 1 > "$W2/official_verify_wave2_draw1.json"
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$W2/official_verify_wave2_draw1.json"

echo "=== ALL WAVE 2 VERIFICATION RECEIPTS COMPLETE ==="
