# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion A, part 5 - Neon's lever 3 (fewer DIV guard bits) together with RPS-1, m = 5.
Neon's arithmetic with (f1, f2) guard bits; 26 digits; best of 33 / 32 (truncated) rotations."""
import gc
import importlib.util
import json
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
p1 = (k >= 4).astype(np.int8)
m, r1, r2, s_seg, du = 5, 20, 20, 6, 5
d = fl.root_d(n, m)
a = d << (9 - m)
delta = n - a * a
del a
out = {}
for f1, f2 in ((5, 2), (4, 2), (5, 1), (4, 1), (3, 1)):
    D1 = neon.nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    del D1
    ho = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)
    N = ((1 << 27) + 2 * P + ho["C_full"]).astype(np.int32)
    info = (ho["ho_err_range"], ho["n_collisions"])
    del P, ho
    gc.collect()
    for name, Nv in (("base", N), ("RPS-1", (2 * ((N + 1) >> 1) + p1).astype(np.int32))):
        Y = neon.nr_div_tapered(Nv, d, 25 - m, 26, 0)
        W = Y.astype(np.uint64)
        del Y, Nv
        np.left_shift(W, k.astype(np.uint64), out=W)
        best = None
        for lo, R in ((0, 33), (1, 32)):
            c, nom = fl.dyadic_ctrl(W, lo, R)
            r = fl.lut_lp(c, R, nom, tgt61, tol)
            del c
            if best is None or r["c_rot"] < best["c_rot"]:
                best = r
        del W
        print(fl.fmt(f"m=5 f=({f1},{f2}) HO{info[0]} coll {info[1]} {name}", best), flush=True)
        out[f"f{f1}{f2}|{name}"] = best
        json.dump(out, open(fl.HERE / "r2_exp2e_results.json", "w"), indent=1)
        gc.collect()
    del N
print("done", round(time.time() - t0, 1), "s")
