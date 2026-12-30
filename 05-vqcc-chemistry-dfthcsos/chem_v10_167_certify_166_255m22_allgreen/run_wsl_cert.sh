#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
VER=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py
REL=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_167_certify_166_255m22_allgreen/release
LOGS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_167_certify_166_255m22_allgreen/verify_logs
idx=0
for salt in "" "allgreen166-A" "allgreen166-B"; do
  echo "=== SALT $idx: '$salt' ==="
  /usr/bin/time -v -o "$LOGS/salt${idx}.time.txt" taskset -c 0,1 "$PY" -B -u "$VER" "$REL" --salt "$salt" > "$LOGS/salt${idx}.json"
  cat "$LOGS/salt${idx}.json" | head -n 30
  grep "Maximum resident set size" "$LOGS/salt${idx}.time.txt"
  idx=$((idx+1))
done