#!/usr/bin/env python3
"""Subprocess-isolated probe of V155 clean generator across cap=38,37,36."""
import json
import os
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent

if len(sys.argv) >= 4 and sys.argv[1] == "--one":
    name = sys.argv[2]
    cap = int(sys.argv[3])
    extra = json.loads(sys.argv[4])
    sys.path.insert(0, str(WORK))
    import probe_v155 as P
    out_kmx = WORK / f"probe_{name}.kmx"
    P.build_and_profile(cap=cap, extra_cfg=extra, tag_name=name, out_kmx=out_kmx)
    sys.exit(0)

tests = [
    ("cap38_base", 38, {"norm_p1free": 1}),
    ("cap38_fwd22", 38, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 38, "ep_cap": 2}),
    ("cap37_fwd22", 37, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 37, "ep_cap": 2}),
    ("cap36_fwd22", 36, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 36, "ep_cap": 2}),
]

env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
for name, cap, extra in tests:
    print(f"\n================ {name} (cap={cap}) ================", flush=True)
    r = subprocess.run(
        [sys.executable, "-B", __file__, "--one", name, str(cap), json.dumps(extra)],
        env=env, capture_output=True, text=True
    )
    print(r.stdout, end="", flush=True)
    if r.returncode != 0:
        print(f"FAILED {name} (rc={r.returncode}):\n{r.stderr}", flush=True)
