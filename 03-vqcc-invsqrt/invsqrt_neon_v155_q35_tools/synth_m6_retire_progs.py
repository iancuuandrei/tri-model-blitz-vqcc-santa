#!/usr/bin/env python3
"""Dump exact m=6 retire truth tables (robust across H1 perturbations) and synthesize exact min-AND programs via WSL cadical153!"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
OUT = WORK / "m6_progs"
OUT.mkdir(exist_ok=True)
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
# Collect truth tables across BOTH F1=5 std and F1=4 ex (plus +/- 4 U jitter) so programs are 100% H1-independent!
_, q1_6, _ = DC.div_trace(delta6 << 4, d6, 11, [0, 0, 0, 0, 1, 2, 3])
_, P6, _ = DC.div_trace(q1_6, d6, 11, [0, 0, 0, 0, 1, 2, 3])
y6 = -((P6 + 1) >> 1)
T6 = y6 >> 6
yt6 = (T6.astype(np.float64) + 0.5) * 128.0
h6 = np.round(RM.f_ideal(yt6) - yt6).astype(np.int64)
U0 = 2 * y6 + h6

# Union patterns across U0 - 4, U0, U0 + 4!
Ys = [RM.main_rows(U0 + du, d6, 6, 5, 1, "zero") for du in (-4, 0, 4)]
Y_all = np.concatenate(Ys)
v_all = np.concatenate([v6, v6, v6])

v_cols = [((v_all >> i) & 1) for i in range(6)]
v_names = [f"q{16+i}" for i in range(6)]
w_cols = {b: ((Y_all >> b) & 1) for b in range(20, 26)}

specs = [
    ("m6_w24", ["q18", "q19", "q20", "q21", "w23"], [v_cols[2], v_cols[3], v_cols[4], v_cols[5], w_cols[23]], w_cols[24], 4),
    ("m6_w23", ["q17", "q18", "q19", "q20", "q21", "w22"], [v_cols[1], v_cols[2], v_cols[3], v_cols[4], v_cols[5], w_cols[22]], w_cols[23], 5),
    ("m6_w22", ["q16", "q17", "q18", "q19", "q20", "q21", "w21"], v_cols + [w_cols[21]], w_cols[22], 7),
    ("m6_q21", ["w24", "w25", "q20"], [w_cols[24], w_cols[25], v_cols[4]], v_cols[5], 2),
    ("m6_q20", ["w23", "w24", "w25", "q18", "q19"], [w_cols[23], w_cols[24], w_cols[25], v_cols[2], v_cols[3]], v_cols[4], 4),
    ("m6_q19", ["w22", "w23", "w24", "w25", "q16", "q17", "q18"], [w_cols[22], w_cols[23], w_cols[24], w_cols[25], v_cols[0], v_cols[1], v_cols[2]], v_cols[3], 6),
    ("m6_q18", ["w20", "w21", "w22", "w23", "w24", "w25", "q17"], [w_cols[20], w_cols[21], w_cols[22], w_cols[23], w_cols[24], w_cols[25], v_cols[1]], v_cols[2], 7),
]

for name, in_names, in_arrs, tgt_arr, kmax in specs:
    r = len(in_arrs)
    code = np.zeros(len(tgt_arr), dtype=np.int64)
    for i, a in enumerate(in_arrs):
        code |= a.astype(np.int64) << i
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, tgt_arr); np.minimum.at(mn, inv, tgt_arr)
    bad = int((mx != mn).sum())
    print(f"{name}: {r} inputs, {len(u)}/{1<<r} patterns, conflicts={bad}", flush=True)
    assert bad == 0, f"Conflicts in {name}!"
    rows = len(u)
    inputs_json = []
    for i, nm in enumerate(in_names):
        tt = 0
        for row_i, pat in enumerate(u.tolist()):
            if (pat >> i) & 1:
                tt |= 1 << row_i
        inputs_json.append({"name": nm, "tt": hex(tt)})
    tg_tt = 0
    for row_i, val in enumerate(mx.tolist()):
        if val:
            tg_tt |= 1 << row_i
    prob = {"rows": rows, "inputs": inputs_json, "target": hex(tg_tt)}
    p_path = OUT / f"{name}_prob.json"
    p_path.write_text(json.dumps(prob, indent=1))

# Run WSL cadical153 min-AND search for each problem!
wsl_tools = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/v155_src/tools"
wsl_out = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m6_progs"
wsl_py = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
for name, _, _, _, kmax in specs:
    print(f"Synthesizing {name} (kmax={kmax})...", flush=True)
    cmd = ["wsl", wsl_py, f"{wsl_tools}/invsqrt_fk_minand_sb.py", str(kmax),
           f"{wsl_out}/{name}_prob.json", "solver=cadical153", f"out={wsl_out}/{name}_prog.json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    for ln in (r.stdout or "").splitlines()[-4:]:
        print("  " + ln, flush=True)
    if r.returncode != 0:
        print("  ERR:", (r.stderr or "")[-400:], flush=True)
