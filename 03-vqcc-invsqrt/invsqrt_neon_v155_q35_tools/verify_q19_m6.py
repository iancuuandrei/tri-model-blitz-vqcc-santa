#!/usr/bin/env python3
"""Verify sc8_q19.prog.json on all 3,133,452 m=6 inputs (with +/-4 U jitter)."""
import json, sys, numpy as np
from pathlib import Path
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, r37_inv_40_model as RM, r54_inv_tail_dc as DC

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
_, q1, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,0,1,2,3])
_, P, _ = DC.div_trace(q1, d6, 11, [0,0,0,0,1,2,3])
y6 = -((P + 1) >> 1)
T6 = y6 >> 6
U0 = 2 * y6 + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)

prog = json.loads((SRC / "fcsup/sc8_q19.prog.json").read_text())
print("sc8_q19 inputs:", prog["inputs"], "gates:", len(prog["gates"]))

for du in (-4, 0, 4):
    Y = RM.main_rows(U0 + du, d6, 6, 5, 1, "zero")
    env = {f"q{16+i}": ((v6 >> i) & 1) for i in range(6)}
    for b in range(20, 26):
        env[f"w{b}"] = (Y >> b) & 1
    vals = [env[nm] for nm in prog["inputs"]]
    for g in prog["gates"]:
        a = np.zeros_like(v6)
        for ix in g["left"]: a ^= 1 if ix == -1 else vals[ix]
        b = np.zeros_like(v6)
        for ix in g["right"]: b ^= 1 if ix == -1 else vals[ix]
        vals.append(a & b)
    out = np.zeros_like(v6)
    for ix in prog["outputs"][0]:
        out ^= 1 if ix == -1 else vals[ix]
    bad = int((out != env["q19"]).sum())
    print(f"  du={du:+d}: bad={bad}/3133452")
