#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200
cd "$WORK/src"

mkdir -p "$WORK/coded_best_2250"
cp "$WORK/coded_super_v2_polish/factor.npz" "$WORK/coded_best_2250/factor.npz"
for k in 2 3 6 8 9 12 13 14; do
    cp "$WORK/coded_super_v2/angle_k_$k.plan" "$WORK/coded_best_2250/angle_k_$k.plan"
done
cp "$WORK/coded_super_v2_polish/angle_k_4.plan" "$WORK/coded_best_2250/angle_k_4.plan"
cp "$WORK/coded_super_v2_polish/angle_k_10.plan" "$WORK/coded_best_2250/angle_k_10.plan"

"$PY" - <<'EOF'
import numpy as np
from pathlib import Path
import emit, kickmix as km
from synth import deadmask

work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
base = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200")
g = np.load(base / "guarded.npz")
d = np.load(work / "coded_best_2250/factor.npz")
w0 = g["angle_words"].astype(np.int64)
w1 = d["angle_words"].astype(np.int64)
dead = deadmask(w0, g["tree_edges"])
diff = w1 != w0
assert not np.any(diff & ~dead), "LIVE CELL CHANGED!"
print(f"Dead-cell audit PASS: {int(diff.sum())} dead words changed, 0 live words changed!", flush=True)

delta = w1.reshape(len(w1), 15, 5).transpose(1, 0, 2).copy()
delta[1:] ^= delta[:-1]
tot = 0
for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
    plan = work / f"coded_best_2250/angle_k_{k}.plan"
    c = emit.emit(plan)
    r = emit.prove(c, delta[k])
    tot += r["ccx"]
    print(f"  PROVED k={k:2d}: ccx={r['ccx']} Q={r['qubits']} z_pow={r['z_pow']} wc={r['word_controls']} clean={r['clean_workspace']} phase0={r['phase_coefficients_zero']}", flush=True)
print(f"=== ALL 10 CODED LOADERS SYMBOLICALLY PROVED: {tot} CCX (vs 2258 baseline = -{2258-tot} CCX!) ===", flush=True)
EOF
