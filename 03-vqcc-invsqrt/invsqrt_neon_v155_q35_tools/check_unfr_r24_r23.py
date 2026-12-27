#!/usr/bin/env python3
"""Check unframed R24[7](v, R24[6]), d23(v, R24[7]), d22(v, R23[7]) and width-0 SAT for m6_r24_o7f!"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
OUT = WORK / "m6_progs"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, r37_inv_40_model as RM, r54_inv_tail_dc as DC

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
_, q1, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P, _ = DC.div_trace(q1, d6, 11, [0,0,0,1,2,3,4])
y6 = -((P + 1) >> 1); T6 = y6 >> 6
U0 = 2 * y6 + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)
U_all = np.concatenate([U0 - 4, U0, U0 + 4])
d_all = np.concatenate([d6, d6, d6])
v_all = np.concatenate([v6, v6, v6])

N = (np.int64(1) << 34) + (U_all << 7)
R26 = N - (d_all << 26)
R25 = R26 - (d_all << 25)
d24 = (R25 < 0).astype(np.int64)
R24 = R25 + np.where(d24 == 1, d_all << 24, -(d_all << 24))
d23 = (R24 < 0).astype(np.int64)
R23 = R24 + np.where(d23 == 1, d_all << 23, -(d_all << 23))
d22 = (R23 < 0).astype(np.int64)

r24w = (R24 >> 24) & 511
r23w = (R23 >> 23) & 511
vb = [(v_all >> i) & 1 for i in range(6)]
vnm = [f"v{i}" for i in range(6)]

wsl_py = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
wsl_ss = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/v155_src/tools/inv_i39_ssat.py"
wsl_sb = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/v155_src/tools/invsqrt_fk_minand_sb.py"
wsl_out = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m6_progs"

for name, in_names, in_arrs, tgt_arr, tmpls in [
    ("m6_r24_o7_unfr", vnm + ["o6"], vb + [(r24w >> 6) & 1], (r24w >> 7) & 1, ["2:1,2:1", "3:1,2:1"]),
    ("m6_r24_d23_unfr", vnm + ["o7"], vb + [(r24w >> 7) & 1], d23, ["2:1", "2:0"]),
    ("m6_r23_d22_unfr", vnm + ["o7"], vb + [(r23w >> 7) & 1], d22, ["3:1", "2:1,2:1"]),
]:
    code = np.zeros(len(tgt_arr), dtype=np.int64)
    for i, a in enumerate(in_arrs): code |= (a & 1) << i
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, tgt_arr & 1); np.minimum.at(mn, inv, tgt_arr & 1)
    bad = int((mx != mn).sum())
    print(f"{name:18s}: {len(u)}/{1<<len(in_names)} pats, conf={bad}", flush=True)
    if bad == 0:
        ins_j = [{"name": nm, "tt": hex(sum((1 << r) for r, p in enumerate(u.tolist()) if (p >> i) & 1))} for i, nm in enumerate(in_names)]
        tg_tt = sum((1 << r) for r, val in enumerate(mx.tolist()) if val)
        (OUT / f"{name}_prob.json").write_text(json.dumps({"rows": len(u), "inputs": ins_j, "target": hex(tg_tt)}, indent=1))
        for t_ in tmpls:
            r = subprocess.run(["wsl", wsl_py, wsl_ss, t_, f"{wsl_out}/{name}_prob.json", "solver=cadical153", f"out={wsl_out}/{name}_{t_.replace(':','_')}.json", f"name={name}"], capture_output=True, text=True)
            print("  " + t_ + ":", " | ".join(ln for ln in (r.stdout or "").splitlines() if "SAT" in ln or "UNSAT" in ln), flush=True)
            if "SAT" in (r.stdout or "") and "UNSAT" not in (r.stdout or ""):
                break
