#!/usr/bin/env bash
set -euo pipefail
WORK="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m"
BIN="$WORK/bin"
mkdir -p "$WORK/jc_fast47" "$WORK/jc_fast38"

echo "=== 1. Fast 4|7 exact pairing + column kills on r383 slots 8, 13, 3 ==="
"$BIN/gen_dfthcsos_compile" "$WORK/words_r383.npy" "$WORK/jc_fast47" \
  --J 5 --brot 7 --no-wires --engine 47 --pairing exact --kills column \
  --tries 8 --seed 42 --k 8,13,3 2>&1

echo "=== 2. Fast 3|8 on guarded slot 0 (VQ_E38_BUDGET=21 VQ_E38_SEEDS=2) ==="
VQ_E38_BUDGET=21 VQ_E38_SEEDS=2 "$BIN/gen_dfthcsos_compile" "$WORK/words_guarded.npy" "$WORK/jc_fast38" \
  --J 5 --brot 7 --no-wires --engine 38 --seed 42 --k 0 2>&1
