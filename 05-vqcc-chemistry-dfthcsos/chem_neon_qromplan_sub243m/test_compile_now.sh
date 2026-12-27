#!/usr/bin/env bash
set -euo pipefail
WORK="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m"
BIN="$WORK/bin"
mkdir -p "$WORK/jc_test_47_r383" "$WORK/jc_test_38"

echo "=== 1. gen_dfthcsos_compile --no-wires --engine 47 --pairing exact --kills exact --dead on ALL 15 loaders of r383 ==="
"$BIN/gen_dfthcsos_compile" "$WORK/words_r383.npy" "$WORK/jc_test_47_r383" \
  --J 5 --brot 7 --no-wires --engine 47 --pairing exact --kills exact \
  --dead "$WORK/dead_r383.npy" --tries 4 --seed 42 2>&1 | tee "$WORK/jc_test_47_r383/run.log"

echo "=== 2. gen_dfthcsos_compile --no-wires --engine 38 on guarded (slots 0, 1) with VQ_E38_BUDGET=21 VQ_E38_SEEDS=2 ==="
VQ_E38_BUDGET=21 VQ_E38_SEEDS=2 "$BIN/gen_dfthcsos_compile" "$WORK/words_guarded.npy" "$WORK/jc_test_38" \
  --J 5 --brot 7 --no-wires --engine 38 --seed 42 --k 0,1 2>&1 | tee "$WORK/jc_test_38/run.log"
