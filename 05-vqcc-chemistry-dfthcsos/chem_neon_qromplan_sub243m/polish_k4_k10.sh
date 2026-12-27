#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
cd "$WORK/src"
"$PY" - <<'EOF'
import json, time
import numpy as np
from pathlib import Path
from holes_super import build_super_loader

work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
d = dict(np.load(work / "coded_super_v2/factor.npz"))
w = d["angle_words"].astype(np.int64).copy()
tree = d["tree_edges"].astype(np.int64)

# Try extra seeds on k=4 (currently 228 -> target 227) and k=10 (currently 225 -> target 223..224)
# Note: k=4 and k=10 are BOTH followed by uncoded 3|8 slots (5 and 11), so editing dead cells of k=4 or k=10
# does NOT affect any other coded loader!
out_dir = work / "coded_super_v2_polish"
out_dir.mkdir(exist_ok=True)
for k, target in [(4, 227), (10, 224)]:
    best_ccx = 999
    for sd in [303, 404, 505, 606, 707]:
        ccx, w_new, rep = build_super_loader(k, w, tree, out_dir / f"s{sd}", seed=sd)
        print(f"POLISH k={k} seed={sd}: CCX={ccx} prods={[g['products'] for g in rep['groups']]}", flush=True)
        if ccx < best_ccx:
            best_ccx = ccx
            (out_dir / f"angle_k_{k}.plan").write_bytes((out_dir / f"s{sd}/angle_k_{k}.plan").read_bytes())
            w[:, 5*k:5*k+5] = w_new[:, 5*k:5*k+5]
            d["angle_words"] = w
            np.savez(out_dir / "factor.npz", **d)
        if best_ccx <= target:
            print(f"  >>> HIT TARGET {target} ON k={k}!! <<<", flush=True)
            break
EOF
