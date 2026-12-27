#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200
BIN="$WORK/bin/gen_dfthcsos_compile"

"$PY" - <<'EOF'
import numpy as np
from pathlib import Path
base = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200")
work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
d = np.load(base / "guarded.npz")
w = d["angle_words"].astype(np.int64)
tree = d["tree_edges"]
A = w.shape[0]
live = np.zeros((A, 76), bool); live[:, 0] = 1
dead = np.zeros_like(w, np.int64)
for i, (a, b) in enumerate(tree):
    dead[:, i] = (~live[:, a]).astype(np.int64)
    live[:, b] = live[:, a] & (w[:, i] % 64 != 0)
    live[:, a] &= (w[:, i] % 64 != 32)
np.save(work / "tmp_guarded_words.npy", w)
np.save(work / "tmp_guarded_dead_i64.npy", dead)
EOF

export VQ_E38_EARLY=26 VQ_E38_PEEL=1 VQ_E38_BUDGET=15
mkdir -p "$WORK/probe38_fast"
echo "=== Fast --engine 38 on k=0, 1, 5, 7, 11 (NO dead) ==="
"$BIN" "$WORK/tmp_guarded_words.npy" "$WORK/probe38_fast" --k 0,1,5,7,11 --no-wires --engine 38 --seed 1
echo "=== Inspect plane counts in probe38_fast ==="
"$PY" - <<'EOF'
from pathlib import Path
d = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/probe38_fast")
for k in [0, 1, 5, 7, 11]:
    p = d / f"angle_k_{k}.plan"
    if not p.exists(): continue
    lines = p.read_text().splitlines()
    tot = sum(l.startswith("s ") for l in lines)
    out = sum(l.startswith("s ") and 11 <= int(l.split()[1]) < 46 for l in lines)
    print(f"k={k:2d}: total_s={tot}, out_prods={out}, cache={tot-out}")
EOF
