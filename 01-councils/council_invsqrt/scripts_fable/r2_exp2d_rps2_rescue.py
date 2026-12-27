# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion A, part 4 - can structural RPS-2 be rescued?

(a) class-aware free carry: the heaviest passenger value 3 (k >= 6) is cancelled by injecting
    -4*[k>=6] as a carry-in at weight 4 of the correction adder (one AND for the flag), so the
    arithmetic perturbation is {0, 1, 2, -1} instead of {0, 1, 2, 3};
(b) the same structural construction on an EXACT upstream (ideal P and C, only the two cuts),
    to measure how much upstream error structural RPS-2 can tolerate.
m = 6, 26 digits, 33 rotations, Neon's MAIN rows.
"""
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
lq = np.where(k >= 8, 3, k & 3)
p2 = ((lq >> 1) + 2 * (k >= 4)).astype(np.int8)
heavy = (p2 == 3).astype(np.int8)
del lq
m = 6
f1, f2, r1, r2, s_seg, du = 5, 2, 19, 19, 5, 5
d = fl.root_d(n, m)
a = d << (9 - m)
delta = n - a * a
out = {}


def run(tag, Nv):
    Y = neon.nr_div_tapered(Nv.astype(np.int32), d, 25 - m, 26, 0)
    W = Y.astype(np.uint64)
    del Y
    np.left_shift(W, k.astype(np.uint64), out=W)
    c, nom = fl.dyadic_ctrl(W, 0, 33)
    del W
    r = fl.lut_lp(c, 33, nom, tgt61, tol)
    print(fl.fmt(f"m={m} {tag}", r), flush=True)
    out[tag] = r
    json.dump(out, open(fl.HERE / "r2_exp2d_results.json", "w"), indent=1)
    gc.collect()


# (a) Neon's real arithmetic
D1 = neon.nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
del D1
C = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)["C_full"]
for c_off in (2, 3):
    run(f"real, structural + free carry, c_off={c_off}",
        (1 << 27) + 4 * (P >> 1) + 4 * ((C + c_off) >> 2) + p2 - 4 * heavy)
del P, C
gc.collect()
# (b) exact upstream: eps = delta / a^2, linear part X = -2^26 eps, correction = rest
eps = delta.astype(np.float64) / (a.astype(np.float64) ** 2)
lin = -float(1 << 26) * eps
cor = float(1 << 27) * ((1.0 + eps) ** -0.5 - 1.0) - lin
del eps
Pid = np.floor(lin / 2.0).astype(np.int64)            # ideal floor quotient, P-unit = 2 N-LSB
Cid = np.rint(cor).astype(np.int64)
del lin, cor
run("exact upstream, base (2P + C)", (1 << 27) + 2 * Pid + Cid)
run("exact upstream, RPS-1 (C even)", (1 << 27) + 2 * Pid + 2 * ((Cid + 1) >> 1) + (k >= 4))
run("exact upstream, structural RPS-2 c_off=2", (1 << 27) + 4 * (Pid >> 1) + 4 * ((Cid + 2) >> 2) + p2)
run("exact upstream, structural RPS-2 + free carry c_off=3",
    (1 << 27) + 4 * (Pid >> 1) + 4 * ((Cid + 3) >> 2) + p2 - 4 * heavy)
print("done", round(time.time() - t0, 1), "s")
