#!/usr/bin/env python3
"""1-second check: synthesize width-0 (0 temps!) formula for d23 = R24[8] from (v0..5, R24[7])!"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"; OUT = WORK / "m6_progs"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM

d = np.load(WORK / "m6_full_cache.npz")
d6, y_ex = d["d6"], d["y_ex"]
v6 = (d6 >> 1) & 63
T6 = y_ex >> 6
U0 = 2 * y_ex + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)
U_all = np.concatenate([U0 - 4, U0, U0 + 4])
d_all = np.concatenate([d6, d6, d6]); v_all = np.concatenate([v6, v6, v6])

N = (np.int64(1) << 34) + (U_all << 7)
R25 = N - (d_all << 26) - (d_all << 25)
d24 = (R25 < 0).astype(np.int64)
R24 = R25 + np.where(d24 == 1, d_all << 24, -(d_all << 24))
d23 = (R24 < 0).astype(np.int64)
o7 = (R24 >> 31) & 1  # bit 7 of R24>>24!
vb = [(v_all >> i) & 1 for i in range(6)]
cols = vb + [o7]
code = np.zeros(len(d23), dtype=np.int64)
for i, c in enumerate(cols): code |= c << i
u, inv = np.unique(code, return_inverse=True)
mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
np.maximum.at(mx, inv, d23); np.minimum.at(mn, inv, d23)
print(f"d23 from (v0..5, R24[7]): {len(u)}/128 pats, conf={int((mx!=mn).sum())}", flush=True)
assert int((mx != mn).sum()) == 0
in_names = [f"v{i}" for i in range(6)] + ["o7"]
ins_j = [{"name": nm, "tt": hex(sum((1 << r) for r, p in enumerate(u.tolist()) if (p >> i) & 1))} for i, nm in enumerate(in_names)]
tg_tt = sum((1 << r) for r, val in enumerate(mx.tolist()) if val)
(OUT / "m6_d23_unfr_prob.json").write_text(json.dumps({"rows": len(u), "inputs": ins_j, "target": hex(tg_tt)}, indent=1))

wsl_py = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
wsl_ss = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/v155_src/tools/inv_i39_ssat.py"
wsl_out = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m6_progs"
for tmpl in ["1:0", "2:0", "3:0", "2:1"]:
    r = subprocess.run(["wsl", wsl_py, wsl_ss, tmpl, f"{wsl_out}/m6_d23_unfr_prob.json", "solver=cadical153", f"out={wsl_out}/m6_d23_unfr_{tmpl.replace(':','_')}.json", "name=d23"], capture_output=True, text=True)
    print(f"  {tmpl}:", " | ".join(ln for ln in (r.stdout or "").splitlines() if "SAT" in ln or "UNSAT" in ln), flush=True)
    if "SAT" in (r.stdout or "") and "UNSAT" not in (r.stdout or ""):
        break
