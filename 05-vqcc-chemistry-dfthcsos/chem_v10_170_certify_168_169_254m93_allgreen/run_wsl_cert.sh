#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
VER=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py
REL=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_170_certify_168_169_254m93_allgreen/release
LOGS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_170_certify_168_169_254m93_allgreen/verify_logs
idx=0
for salt in "" "allgreen170-A" "allgreen170-B"; do
  echo "=== SALT $idx: '$salt' ==="
  /usr/bin/time -v -o "$LOGS/salt${idx}.time.txt" taskset -c 0,1 "$PY" -B -u "$VER" "$REL" --salt "$salt" > "$LOGS/salt${idx}.json"
  head -n 30 "$LOGS/salt${idx}.json"
  grep "Maximum resident set size" "$LOGS/salt${idx}.time.txt"
  idx=$((idx+1))
done
