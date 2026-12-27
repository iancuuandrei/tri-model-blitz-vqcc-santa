#!/usr/bin/env python3
"""Exact 3,133,452-input model check for V155 F1=4 parity-slot + exact cfg_M calibration."""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
CFG = WORK / "v155_src/cfg/cfg_M.json"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import invsqrt_fc2_patch_h1c as H1C
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC
from inv_i39_chicheck import chi

cfg = json.loads(CFG.read_text())
o = H1C.opts(cfg)

Tt = np.arange(-1024, 1024, dtype=np.int64)
y_probe = (Tt << 9)
U_model, _ = H1C.model_U(y_probe, o)
hn = U_model - y_probe

# ALSO compute exact ideal h(T) for reference!
yt = (Tt.astype(np.float64) + 0.5) * 512.0
h_ideal = np.round(RM.f_ideal(yt) - yt).astype(np.int64)
print(f"cfg_M model_U: hn [{hn.min()},{hn.max()}], max|hn - h_ideal|={np.abs(hn - h_ideal).max()}", flush=True)

# Wait: what does sw["vals"] + cinp do relative to model_U? Let's check actual h(T) directly from sw!
# First check why F1=5 failed with model_U vs h_ideal!
x = np.arange(1, 3133452 + 1, dtype=np.int64)
n, k, Q, d, delta = F8.ref_chain(x, 7)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(U, d, k, N=26, use_mt=True):
    Y = DC.main_trace(U, d)[0] if use_mt else ((F8.ref_main(U, d, 7, 6) >> 1) << 1)
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k, N)
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=100)
    return mg, conv, rot_eq(mg, fire.shape[0])

# Test F1=5 with actual circuit sched1/sched2 (DC.S1=[0,0,0,2,3,4,5,6] vs [0,0,1,2,3,4,5,6])
for hname, htab in [("model_U(off=0)", hn), ("model_U(off=-1)", hn - 1), ("h_ideal(off=0)", h_ideal), ("h_ideal(off=-1)", h_ideal - 1)]:
    _, q1, _ = DC.div_trace(delta << 5, d, 10, [0, 0, 1, 2, 3, 4, 5, 6])
    _, P, _ = DC.div2_true(q1, d)
    y = -((P + 1) >> 1)
    T = y >> 9
    U = y + htab[T + 1024]
    mg, conv, req = lp_eval(U, d, k, 26)
    req_s = f"{req:.2f}" if req else "FAIL"
    print(f"F1=5 {hname:16s}: mg={mg:12.0f} conv={conv} rot_eq={req_s}", flush=True)

# Now test F1=4 parity slot with BOTH model_U(off=0/-1) and h_ideal(off=0/-1) across sched1/sched2!
for cname, s1, s2 in [
    ("F1=4 std", [0, 0, 1, 2, 3, 4, 5, 6], [0, 0, 1, 2, 3, 4, 6, 6]),
    ("F1=4 r56", [0, 0, 0, 0, 1, 2, 4, 5], [0, 0, 0, 0, 1, 3, 4, 5]),
    ("F1=4 m7b", [0, 0, 0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 2, 3, 5, 5]),
]:
    _, q1, _ = DC.div_trace(delta << 4, d, 9, s1)
    _, P, _ = DC.div_trace(q1, d, 9, s2)
    y = -((P + 1) >> 1)
    T = y >> 8
    Tf_in = np.where(T < 0, ~T, T) & 1023
    z = (Tf_in >> 6) & 15
    for hname, htab in [("model_U", hn), ("model_U-1", hn - 1), ("h_ideal", h_ideal)]:
        for par in (0, 1):
            t_bit = (T & 1) ^ par
            hnv = htab[T + 1024]
            for mname, huse in [("up(+b)", hnv + ((hnv ^ t_bit) & 1)), ("clr(-u+t)", (hnv & ~1) + t_bit)]:
                U = 2 * y + huse
                Ls = ((2 * y) & 511) + huse
                C = Ls >> 9
                Lpp = Ls & 511
                ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
                chi_bad = int((ch != (C >> 1)).sum())
                c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
                inj_ok = len(np.unique(U)) == len(np.unique(y))
                mg, conv, req = lp_eval(U, d, k, 26)
                req_s = f"{req:.2f}" if req else "FAIL"
                if mg > 0 or (hname == "model_U" and par == 0):
                    print(f"  {cname} {hname:9s} par={par} {mname:9s}: chi_bad={chi_bad} c0_bad={c0_bad} inj={inj_ok} mg={mg:12.0f} conv={conv} rot_eq={req_s}", flush=True)
