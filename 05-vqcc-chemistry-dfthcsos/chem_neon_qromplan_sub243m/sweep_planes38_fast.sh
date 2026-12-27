#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
cd "$WORK"

"$PY" - <<'EOF'
import json, subprocess, time
import numpy as np
from pathlib import Path

work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
# Wait — use coded_super_v2_polish/factor.npz (has k=4:227, k=6:227, k=10:224, k=3:222, k=9:223!)
npz_p = work / "coded_super_v2_polish/factor.npz"
words = np.load(npz_p)["angle_words"].astype(np.uint8)
bin_p = str(work / "bin/fast_plane38")
out_dir = work / "planes_v2"
out_dir.mkdir(exist_ok=True)

for k in [5, 7, 11, 0, 1]:
    t0 = time.time()
    dk = words[:, 5*k:5*k+5] ^ (words[:, 5*k-5:5*k] if k else 0)
    inp = np.ascontiguousarray(dk, np.uint8).tobytes()
    p = subprocess.Popen([bin_p, "16", str(2000 * k)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(inp)
    assert p.returncode == 0
    best = []
    hist = {}
    for i, line in enumerate(out.decode().splitlines()):
        v = line.split()
        dim_r, waste, n_p = int(v[0]), int(v[1]), int(v[2])
        hist[n_p] = hist.get(n_p, 0) + 1
        terms = [(int(y), int(z), int(a, 16), int(b, 16), int(s))
                 for y, z, a, b, s in zip(*[v[u::5] for u in range(3, 8)])]
        if k == 0:
            terms = [(170, 0, sum(1 << j for j in range(1, 153, 2)), 0, 0),
                     (204, 0, sum(1 << j for j in range(1, 153, 2)), 0, 0)] + terms
        best.append((n_p, waste, i, terms))
    best.sort(key=lambda x: (x[0], x[1]))
    with (out_dir / f"{k}.jsonl").open("w") as f:
        for n_p, waste, sd, terms in best:
            print(json.dumps([sd, waste, terms]), file=f)
    print(f"k={k:2d} ({time.time()-t0:.1f}s): min_pieces={best[0][0]} (total_len={len(best[0][3])}) hist={dict(sorted(hist.items()))}", flush=True)
EOF
