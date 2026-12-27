#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix

V=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py
P=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/prototype
PY=/home/andrei/opus55_venv/bin/python3.13

echo "=== OFFICIAL A: v1 default salt (--max-workers 1, low-RAM safe) ==="
$PY "$V" "$P/qv2_neon_mbu_q889.kmb" --max-workers 1 > "$P/official_verify_v1_default.json"
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$P/official_verify_v1_default.json"

echo "=== OFFICIAL B: v2 salt=dqi_draw_1 (--max-workers 1, low-RAM safe) ==="
$PY "$V" "$P/qv2_neon_mbu_q889_v2.kmb" --salt dqi_draw_1 --max-workers 1 > "$P/official_verify_v2_draw1.json"
grep -E '"(status|score|toffoli_count|max_toffoli_count|num_qubits|value_errors|phase_errors|repetition_factor|circuit_sha256)"' "$P/official_verify_v2_draw1.json"

echo "ALL OFFICIAL VERIFIER RECEIPTS COMPLETE!"
