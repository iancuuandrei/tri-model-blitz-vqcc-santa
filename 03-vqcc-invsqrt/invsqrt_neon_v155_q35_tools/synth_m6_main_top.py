#!/usr/bin/env python3
"""Synthesize exact minimal 1-3 AND formulas for m=6 MAIN entry (R25 chain, d24, R24f[7], d23f, d22f)
so MAIN fits strictly in Q = 36 qubits with 0 extra wires!"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
OUT = WORK / "m6_progs"; OUT.mkdir(exist_ok=True)
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, r37_inv_40_model as RM, r54_inv_tail_dc as DC

# Use ALL legal (v, u') AND actual 3.13M traces (with +/-4 U jitter so 100% H1-independent!)
x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
_, q1, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P, _ = DC.div_trace(q1, d6, 11, [0,0,0,1,2,3,4])
y6 = -((P + 1) >> 1); T6 = y6 >> 6
U0 = 2 * y6 + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)

# Union over du in (-4, 0, +4) AND both F1=4 std & ex!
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

r25w = (R25 >> 25) & 511
r24w = (R24 >> 24) & 511
r23w = (R23 >> 23) & 511
r24f = r24w ^ np.where(d24 == 1, 511, 0)
r23f = r23w ^ np.where(d23 == 1, 511, 0)
vb = [(v_all >> i) & 1 for i in range(6)]
vnm = [f"v{i}" for i in range(6)]

specs = [
    ("m6_r25_b4", vnm + ["w"], vb + [(r25w >> 3) & 1], (r25w >> 4) & 1, 2),
    ("m6_r25_b5", vnm + ["w"], vb + [(r25w >> 4) & 1], (r25w >> 5) & 1, 2),
    ("m6_r25_b6", vnm + ["w"], vb + [(r25w >> 5) & 1], (r25w >> 6) & 1, 2),
    ("m6_r25_b7", vnm + ["w"], vb + [(r25w >> 6) & 1], (r25w >> 7) & 1, 2),
    ("m6_r25_b8", vnm + ["w"], vb + [(r25w >> 7) & 1], (r25w >> 8) & 1, 2),
    ("m6_d24_from4", vnm + ["w4"], vb + [(r25w >> 4) & 1], d24, 3),
    ("m6_r24_o7f", vnm + ["d24", "o6f"], vb + [d24, (r24f >> 6) & 1], (r24f >> 7) & 1, 3),
    ("m6_r24_o8f", vnm + ["d24", "o7f"], vb + [d24, (r24f >> 7) & 1], (r24f >> 8) & 1, 3),
    ("m6_r23_o8f", vnm + ["d23", "o7f"], vb + [d23, (r23f >> 7) & 1], (r23f >> 8) & 1, 4),
]

wsl_py = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
wsl_sb = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/v155_src/tools/invsqrt_fk_minand_sb.py"
wsl_out = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m6_progs"

for name, in_names, in_arrs, tgt_arr, kmax in specs:
    code = np.zeros(len(tgt_arr), dtype=np.int64)
    for i, a in enumerate(in_arrs): code |= (a & 1) << i
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, tgt_arr & 1); np.minimum.at(mn, inv, tgt_arr & 1)
    bad = int((mx != mn).sum())
    assert bad == 0, f"Conflicts in {name}: {bad}"
    inputs_json = []
    for i, nm in enumerate(in_names):
        tt = 0
        for r, pat in enumerate(u.tolist()):
            if (pat >> i) & 1: tt |= 1 << r
        inputs_json.append({"name": nm, "tt": hex(tt)})
    tg_tt = 0
    for r, val in enumerate(mx.tolist()):
        if val: tg_tt |= 1 << r
    (OUT / f"{name}_prob.json").write_text(json.dumps({"rows": len(u), "inputs": inputs_json, "target": hex(tg_tt)}, indent=1))
    res = subprocess.run(["wsl", wsl_py, wsl_sb, str(kmax), f"{wsl_out}/{name}_prob.json", "solver=cadical153", f"out={wsl_out}/{name}_prog.json"], capture_output=True, text=True)
    lines = [ln for ln in (res.stdout or "").splitlines() if ln.strip()]
    print(f"{name:14s} ({len(u):3d} pats):", " | ".join(lines[-min(len(lines), 4):]), flush=True)
