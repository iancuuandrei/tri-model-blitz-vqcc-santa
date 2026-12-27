#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
ENC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m
JAKE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc

mkdir -p "$WORK/plane38_build" "$WORK/planes_v2"
cp "$ENC/plane.cc" "$WORK/plane38_build/plane.cc"

# Generate stripped engine38.h + plan.h (exact Apache-2.0 cover38.py recipe!)
"$PY" - <<'EOF'
import shutil
from pathlib import Path
jake_h = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/gen/dfthcsos")
gen = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/plane38_build")
shutil.copyfile(jake_h / "gf2.h", gen / "gf2.h")
plan = (jake_h / "plan.h").read_text().split("inline void emit_forms(")[0]
plan = plan.replace('#include "kit/circ.h"', "").replace('#include "kit/gen.h"', "")
plan += "\n} // namespace vq\n#endif\n"
(gen / "plan.h").write_text(plan)
eng = (jake_h / "engine38.h").read_text()
eng = eng[: eng.index("    compile(pieces, Acol, Bcol);")] + r"""
    printf("%zu %zu %zu", counts.dim_R, counts.waste, pieces.size());
    for (size_t i = 0; i < pieces.size(); i++) {
        const auto &p = pieces[i];
        printf(" %u %u %016llx%016llx%016llx %016llx%016llx%016llx %llu",
               p.y1 << 1, p.y2 << 1,
               (unsigned long long)Acol[i].w[2], (unsigned long long)Acol[i].w[1], (unsigned long long)Acol[i].w[0],
               (unsigned long long)Bcol[i].w[2], (unsigned long long)Bcol[i].w[1], (unsigned long long)Bcol[i].w[0],
               (unsigned long long)p.c);
    }
    puts(""); fflush(stdout);
}
}
#endif
"""
(gen / "engine38.h").write_text(eng)
EOF

g++ -std=c++20 -O3 -march=native -I"$WORK/plane38_build" "$WORK/plane38_build/plane.cc" -o "$WORK/bin/fast_plane38"
echo "Built $WORK/bin/fast_plane38"

# Sweep 100 seeds on k=0, 1, 5, 7, 11 of coded_super_v2/factor.npz!
"$PY" - <<'EOF'
import json, subprocess, time
import numpy as np
from pathlib import Path

work = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m")
words = np.load(work / "coded_super_v2/factor.npz")["angle_words"].astype(np.uint8)
bin_p = str(work / "bin/fast_plane38")
out_dir = work / "planes_v2"

for k in [0, 1, 5, 7, 11]:
    t0 = time.time()
    dk = words[:, 5*k:5*k+5] ^ (words[:, 5*k-5:5*k] if k else 0)
    inp = np.ascontiguousarray(dk, np.uint8).tobytes()
    p = subprocess.Popen([bin_p, "120", str(1000 * k)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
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
        for n_p, waste, sd, terms in best[:20]:
            print(json.dumps([sd, waste, terms]), file=f)
    print(f"k={k:2d} ({time.time()-t0:.1f}s): min_pieces={best[0][0]} (total_len={len(best[0][3])}) hist={dict(sorted(hist.items()))}", flush=True)
EOF
