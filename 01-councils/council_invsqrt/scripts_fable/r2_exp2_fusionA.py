# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion A - RPS x Neon's real m=5, m=6 direct-division arithmetic x ternary towers.

The numerator N is produced by NEON'S OWN functions (scripts_neon/exp17: nr_div_tapered,
compute_zero_coll_ho, same parameters as their certificate), so DIV1/DIV2/HO errors are theirs.
On top of it, for every legal x:
   base   N
   RPS-1  N -> 2*round(N/2) + [k>=4]                      (one scale bit parked)
   RPS-2  N -> 4*round(N/4) + ([k&3 >= 2] + 2*[k>=4])     (two scale bits parked)
and three read-outs:
   D33    26 quotient digits, 33 dyadic rotations
   D32t   26 digits, lowest rotation dropped (truncation)
   D32r   Neon's L35 certificate: the 26-digit quotient ROUNDED to 25 digits (needs the 26th row)
   W25    honest 25-row MAIN on a numerator one bit shorter (the geometry Neon prices at Q=34)
   L2_R31 / L3_R30  Neon's scaled-MAIN ternary towers (scaling by 9/8, 27/16 taken as free, as they do)
Usage: python r2_exp2_fusionA.py [m ...]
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
k, n = fl.norm_k_n()
out = {}


def shl(Y):
    """Y << k as uint64, in place on a fresh int64 array."""
    W = Y.astype(np.uint64)
    np.left_shift(W, k.astype(np.uint64), out=W)
    return W


# self-test of the LP on the ideal positional word (known: 487.49M at 33, 353.57M at 32)
W = (tgt >> np.uint64(28)).astype(np.uint64)
W[0] = 0
for lo, R in ((0, 33), (1, 32)):
    c, nom = fl.dyadic_ctrl(W, lo, R)
    r = fl.lut_lp(c, R, nom, tgt61, tol)
    print(fl.fmt(f"self-test ideal word", r), flush=True)
    out[f"selftest|{R}"] = r
del W, tgt
gc.collect()

lq = np.where(k >= 8, 3, k & 3)
p1 = (k >= 4).astype(np.int8)
p2 = ((lq >> 1) + 2 * (k >= 4)).astype(np.int8)
del lq
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}

for m in [int(a) for a in sys.argv[1:]] or [5, 6]:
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
    print(f"m={m}: Neon HO pairs {ho['n_pairs']} collisions {ho['n_collisions']} err {ho['ho_err_range']}", flush=True)
    del P, ho
    gc.collect()

    def variant(name, base):
        if name == "RPS-1":
            return (2 * ((base + 1) >> 1) + p1).astype(np.int32)
        if name == "RPS-2":
            return (4 * ((base + 2) >> 2) + p2).astype(np.int32)
        return base

    def rec(tag, ctrl, R, nom):
        r = fl.lut_lp(ctrl, R, nom, tgt61, tol)
        print(fl.fmt(f"m={m} {tag}", r), flush=True)
        out[f"m{m}|{tag}"] = r
        json.dump(out, open(fl.HERE / "r2_exp2_results.json", "w"), indent=1)

    for name in ("base", "RPS-1", "RPS-2"):
        Y = neon.nr_div_tapered(variant(name, N), d, 25 - m, 26, 0)
        assert int(Y.min()) >= 1 << 25 and int(Y.max()) < 1 << 26, (int(Y.min()), int(Y.max()))
        W36 = shl(Y)
        c, nom = fl.dyadic_ctrl(W36, 0, 33)
        rec(f"{name:6s} D33  (26 digits, 33 rot)", c, 33, nom)
        c, nom = fl.dyadic_ctrl(W36, 1, 32)
        rec(f"{name:6s} D32t (26 digits, truncated)", c, 32, nom)
        del W36, c
        W36 = shl((Y + 1) >> 1)
        del Y
        W36 <<= np.uint64(1)
        c, nom = fl.dyadic_ctrl(W36, 1, 32)
        rec(f"{name:6s} D32r (Neon L35: rounded)", c, 32, nom)
        del W36, c
        gc.collect()
        for L, R in ((2, 31), (3, 30)):
            f = R - 2 * L
            nb = 3 ** L
            pN = int(np.floor(np.log2(nb)))
            rows = (f + L) + pN - 5
            Ns = variant(name, np.rint(N * (nb / float(1 << pN))).astype(np.int32))
            Y2 = neon.nr_div_tapered(Ns, d, 26 - m, rows, 0)
            del Ns
            w = shl((Y2.astype(np.int64) + 1) >> 1)
            del Y2
            c, nom, RR = fl.tower_ctrl(w, L, f)
            del w
            rec(f"{name:6s} L{L}_R{R} tower", c, RR, nom)
            del c
        gc.collect()
    # honest W = 25: numerator one bit shorter, 25 rows
    for tag, Nh in (("floor", N >> 1), ("round", (N + 1) >> 1)):
        Y = neon.nr_div_tapered(Nh.astype(np.int32), d, 24 - m, 25, 0)
        W36 = shl(Y)
        del Y
        W36 <<= np.uint64(1)
        c, nom = fl.dyadic_ctrl(W36, 1, 32)
        rec(f"W25 honest 25 rows, N>>1 ({tag})", c, 32, nom)
        del W36, c
        gc.collect()
    del N, d
    gc.collect()
print("done", round(time.time() - t0, 1), "s")
