#!/usr/bin/env python3
"""Fast (<30s) probe of V155 at cap=38, 37, 36 with sw['span']=0 and low-temp reversed(sw['clear']) stages."""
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
    P.setup()
    cfg_m = json.loads((P.CFGDIR / "cfg_M.json").read_text())
    sw = cfg_m["h1c"]["sw"]
    rev_stages = list(reversed(sw["clear"]))
    h1c_over = dict(cfg_m["h1c"])
    h1c_over["cubprog"] = str(P.SRC / "cub_rot2e6e_acc.json")
    h1c_over["sw"] = dict(sw, stages=rev_stages, lend=1, span=0, acc=0)
    extra["h1c"] = h1c_over
    out_kmx = WORK / f"probe_{name}.kmx"
    P.build_and_profile(cap=cap, extra_cfg=extra, tag_name=name, out_kmx=out_kmx)
    sys.exit(0)

tests = [
    ("cap38_revsw", 38, {"norm_p1free": 1, "_fc16r23n": 38, "ep_cap": 2}),
    ("cap38_fwd22_revsw", 38, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 38, "ep_cap": 2}),
    ("cap37_fwd22_revsw", 37, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 37, "ep_cap": 2}),
    ("cap36_fwd22_revsw", 36, {"norm_p1free": 1, "_r64_fwd": [23, 22], "_fc16r23n": 36, "ep_cap": 2}),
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
        print(f"FAILED {name} (rc={r.returncode}):\n{r.stderr[-1800:]}", flush=True)
