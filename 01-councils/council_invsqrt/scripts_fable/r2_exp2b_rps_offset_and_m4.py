# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion A, part 2 - rounding offset of RPS-2 and the m = 4 case, on Neon's real arithmetic.

RPS-2 builds N' = 4*floor((N + off)/4) + passenger, passenger in {0..3}.  Its error is in
(off-4+p, off+p]: off = 2 centres class k=0 (passenger 0) and leaves the heaviest class at +5;
off = 1 or 0 trades margin on k = 0 for room on the heavy classes.  26 digits, 33 rotations.
Also m = 4 (Neon P3a arithmetic): base, RPS-1, RPS-2.
"""
import gc
import importlib.util
import json
import sys
import time

import numpy as np

import fable_lib as fl

spec = importlib.util.spec_from_file_location("neon17", str(fl.HERE.parent / "scripts_neon" / "exp17_zero_coll_pascal_cert.py"))
neon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neon)

t0 = time.time()
tgt, tol = fl.load_reference()
tgt61 = tgt & np.uint64(fl.MASK61)
del tgt
k, n = fl.norm_k_n()
lq = np.where(k >= 8, 3, k & 3)
p1 = (k >= 4).astype(np.int8)
p2 = ((lq >> 1) + 2 * (k >= 4)).astype(np.int8)
p2b = ((k >= 4) + 2 * (lq >> 1)).astype(np.int8)          # heavy bit on the rarer flag
del lq
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}
out = {}
for m in [int(a) for a in sys.argv[1:]] or [6, 5, 4]:
    f1, f2, r1, r2, s_seg, du = CFG[m]
    d = fl.root_d(n, m)
    a = d << (9 - m)
    delta = n - a * a
    del a
    D1 = neon.nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    del D1, delta
    ho = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)
    N = ((1 << 27) + 2 * P + ho["C_full"]).astype(np.int32)
    print(f"m={m}: HO err {ho['ho_err_range']} collisions {ho['n_collisions']}", flush=True)
    del P, ho
    gc.collect()
    cases = {"RPS-2 off=1": (4 * ((N + 1) >> 2) + p2), "RPS-2 off=0": (4 * (N >> 2) + p2),
             "RPS-2 off=1 code b": (4 * ((N + 1) >> 2) + p2b)}
    if m == 4:
        cases = {"base": N, "RPS-1": 2 * ((N + 1) >> 1) + p1, "RPS-2 off=2": 4 * ((N + 2) >> 2) + p2, **cases}
    for name, Nv in cases.items():
        Y = neon.nr_div_tapered(Nv.astype(np.int32), d, 25 - m, 26, 0)
        W = Y.astype(np.uint64)
        del Y
        np.left_shift(W, k.astype(np.uint64), out=W)
        for lo, R in ((0, 33), (1, 32)):
            c, nom = fl.dyadic_ctrl(W, lo, R)
            r = fl.lut_lp(c, R, nom, tgt61, tol)
            print(fl.fmt(f"m={m} {name} {'D33' if lo == 0 else 'D32t'}", r), flush=True)
            out[f"m{m}|{name}|{R}"] = r
            del c
            json.dump(out, open(fl.HERE / "r2_exp2b_results.json", "w"), indent=1)
        del W
        gc.collect()
    del N, d, cases
    gc.collect()
print("done", round(time.time() - t0, 1), "s")
