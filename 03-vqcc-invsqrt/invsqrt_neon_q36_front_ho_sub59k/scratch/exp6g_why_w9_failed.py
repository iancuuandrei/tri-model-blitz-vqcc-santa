"""3-second diagnostic: WHY did W9_ideal / W9_f6 fail with bad=2M under fold=P when W10_f6 PASSED?!"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(WS))

import numeric as num44
from router import observable
from exception import offset
import arithmetic as a38
from scratch.exp6d_high_acc_w9_w10_lp import build_tables, T, ideal_C, CODE

tabs = build_tables()
tabs["W9_ideal"] = 2 * np.rint((ideal_C - (T & 1)) / 2.0).astype(np.int64) + (T & 1)

# Check x = 1..500 for W9_ideal vs W10_f6_B1314 vs W9_f6_s12_13_14_15!
x = np.arange(1, 1001, dtype=np.int64)
k, _, q, dr = num44.M.norm_root(x)
d = 2 * q + 1
a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0)
p0, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
tv, tt = num44.reference(x)

for nm in ["W9_ideal", "W9_f6_s12_13_14_15", "W10_f5_s13_14_15_z6", "W10_f6_B1314"]:
    C = tabs[nm]
    p = p0 ^ CODE[np.maximum(0, k - 7)]
    u = 2 * p + C[(p >> 7) + 2048]
    ov = np.flatnonzero((u >= 524288) | (u < -524288))
    y, _ = num44.main(q, np.clip(u, -524288, 524287))
    w = observable(y, np.where(x <= 3, 8, k))
    ee = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tv).view(np.int64)
    ratio = np.abs(ee[3:]) / tt[3:]
    worst = np.argsort(ratio)[-5:][::-1] + 3
    print(f"{nm:24s}: ov_x={x[ov].tolist()} max|e|/tol={ratio.max():.4f} worst={[(int(x[i]), int(k[i]), round(float(ee[i]/tt[i]),3), int(p[i]), int(u[i]), int(C[(p[i]>>7)+2048])) for i in worst]}")

# ALSO check C(T) vs ideal_C at T = -2048, -1, 0, +2047!
for nm in ["W9_ideal", "W9_f6_s12_13_14_15", "W10_f5_s13_14_15_z6"]:
    C = tabs[nm]
    e = C - ideal_C
    badT = np.argsort(np.abs(e))[-5:][::-1]
    print(f"  C_err {nm:22s}: worst T={[(int(T[i]), round(float(e[i]),2), int(C[i])) for i in badT]}")
