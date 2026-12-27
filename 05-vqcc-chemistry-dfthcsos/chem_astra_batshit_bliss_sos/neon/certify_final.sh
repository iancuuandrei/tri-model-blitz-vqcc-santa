#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export KICKMIX_ENGINE_CACHE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/kickmix-engine
export KICKMIX_ENGINE_VERIFIERS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers

PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
ENGINE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
VERIF=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers
cd "$WORK/src"

# 1. Gather all 15 best plans into final_plans/
mkdir -p "$WORK/final_plans"
cp "$WORK/coded_best_mega/factor.npz" "$WORK/final_plans/factor.npz"
for k in 2 3 4 6 8 9 10 12 13 14; do
    cp "$WORK/coded_best_mega/angle_k_$k.plan" "$WORK/final_plans/angle_k_$k.plan"
done
for k in 0 1 5 7 11; do
    cp "$WORK/uncoded_best_mega/angle_k_$k.plan" "$WORK/final_plans/angle_k_$k.plan"
done

echo "=== STEP 1: Emit all 15 KMBs fresh from classical plans + emit.prove() (35-bit arbitrary-z Full-XOR) ==="
rm -rf "$WORK/best"
"$PY" -u "$WORK/src/emit.py" "$WORK/final_plans/factor.npz" "$WORK/best" "$WORK/final_plans"

echo "=== STEP 2: Run 6 Negative Controls on emitted KMB ==="
"$PY" -u "$WORK/src/negative.py" "$WORK/best"

echo "=== STEP 3: Independent C++ AVX-512 gen_dfthcsos_prove verification ==="
"$PY" - <<'EOF'
import numpy as np
from pathlib import Path
work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
np.save(work / "best_words.npy", np.load(work / "best/submission.npz")["angle_words"].astype(np.int64))
EOF
"$WORK/bin/gen_dfthcsos_prove" "$WORK/best" --addresses 1219 --words "$WORK/best_words.npy" | tee "$WORK/best.cpp_prove.json"

echo "=== STEP 4: Fast 7s kickmix-engine prescreen (threads=3) ==="
"$ENGINE" verify dfthcsos "$WORK/best" --threads 3 2>&1 | tee "$WORK/best.engine.log"

echo "=== STEP 5: Official UNMODIFIED Google dfthcsos/verify.py across 3 distinct salts ==="
"$PY" -u "$WORK/src/qualify_neon.py" "$WORK/best" 2>&1 | tee "$WORK/best.verify.log"
