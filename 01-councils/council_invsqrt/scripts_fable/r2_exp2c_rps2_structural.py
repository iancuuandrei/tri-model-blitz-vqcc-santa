# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion A, part 3 - RPS-2 priced structurally instead of by rounding the finished N.

A real RPS-2 cannot round N = 2P + C after the fact.  It has to
   (1) run DIV2 one row shorter:        P -> P >> 1            (floor, one-sided)
   (2) cut the correction at weight 4:  C -> 4*floor((C + c_off)/4)
so N_hi = 4*(P>>1) + 4*floor((C + c_off)/4) has an error window of width 6 instead of 4.
Neon's real m = 6 and m = 5 arithmetic, 26 digits, 33 rotations, passenger = [k&3>=2] + 2[k>=4].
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
p2 = ((lq >> 1) + 2 * (k >= 4)).astype(np.int8)
del lq
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}
out = {}
for m in [int(a) for a in sys.argv[1:]] or [6, 5]:
    f1, f2, r1, r2, s_seg, du = CFG[m]
    d = fl.root_d(n, m)
    a = d << (9 - m)
    delta = n - a * a
    del a
    D1 = neon.nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    del D1, delta
    C = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)["C_full"]
    gc.collect()
    for c_off in (2, 3, 4):
        Nv = ((1 << 27) + 4 * (P >> 1) + 4 * ((C + c_off) >> 2) + p2).astype(np.int32)
        Y = neon.nr_div_tapered(Nv, d, 25 - m, 26, 0)
        del Nv
        W = Y.astype(np.uint64)
        del Y
        np.left_shift(W, k.astype(np.uint64), out=W)
        c, nom = fl.dyadic_ctrl(W, 0, 33)
        del W
        r = fl.lut_lp(c, 33, nom, tgt61, tol)
        del c
        print(fl.fmt(f"m={m} structural RPS-2 c_off={c_off} D33", r), flush=True)
        out[f"m{m}|c_off={c_off}"] = r
        json.dump(out, open(fl.HERE / "r2_exp2c_results.json", "w"), indent=1)
        gc.collect()
    del P, C, d
    gc.collect()
print("done", round(time.time() - t0, 1), "s")
