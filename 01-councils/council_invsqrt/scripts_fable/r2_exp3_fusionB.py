# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / Fusion B - Astra's sqrt(a^2 + 3 Delta) numerator x Neon's base-3 tower x RPS.

Astra's word is y << k with one unit = (1/3) 2^-34 turn, which is why all 36 of its angles are
paid rotations (charge ~255).  But 3 2^31 units are exactly one eighth of a turn, so the word IS a
level-1 ternary tower: trit = top two bits, 30 fine bits, one sub-LSB bit.  Test, on all inputs and
with Astra's own integer model (scripts_astra/root3.py, parameters of f13 and narrow7):
   A36     Astra's read-out, 36 rotations (sanity: 84.3M / 36.3M reported)
   L1_R32  level-1 tower on the same word, 32 rotations, 1-Toffoli trit encoder (Neon exp16b)
   L1_R31  same with the lowest bit dropped
   RPS-2   two scale bits parked on the low wires of U (rounded to a multiple of 4) -> same read-outs
           NB: Astra's inverse uses U mod 2 as a parity; RPS would have to move that parity.
"""
import gc
import json
import sys
import time
from collections import Counter

import numpy as np

import fable_lib as fl

sys.path.insert(0, str(fl.HERE.parent / "scripts_astra"))
import root3  # noqa: E402  (Astra's model, read only)

t0 = time.time()
tgt, tol = fl.load_reference()
tgt61 = tgt & np.uint64(fl.MASK61)
del tgt
CONF = {"A_f13_m6": dict(m=6, F=13, f=5, r2=1, f2=3, cut=11, mode=3, bias=2, f3=1, r3=4),
        "C_narrow7_m7": dict(m=7, F=13, f=5, r2=1, f2=2, cut=12, mode=3, bias=2, f3=1, r3=4)}
out = {}


def rps2(k, d, U):
    lq = np.where(k >= 8, 3, k & 3)
    return 4 * ((U + 2) >> 2) + (lq >> 1) + 2 * (k >= 4)


def word(kw, pre=None):
    w = np.empty(fl.MAX_X, dtype=np.uint64)
    cnt = Counter()
    for x in root3.chunks():
        k, d, z, p, U, y = root3.run(x, counts=cnt, pre=pre, **kw)
        w[int(x[0]) - 1:int(x[-1])] = (y << k).astype(np.uint64)
    return w


for name in (sys.argv[1:] or list(CONF)):
    kw = CONF[name]
    for tag, pre in (("base", None), ("RPS-2", rps2)):
        w = word(kw, pre)
        print(f"{name} {tag}: word built, max bits {int(w.max()).bit_length()}  ({time.time() - t0:.0f} s)", flush=True)

        def rec(lbl, ctrl, R, nom):
            r = fl.lut_lp(ctrl, R, nom, tgt61, tol)
            print(fl.fmt(f"{name} {tag} {lbl}", r), flush=True)
            out[f"{name}|{tag}|{lbl}"] = r
            json.dump(out, open(fl.HERE / "r2_exp3_results.json", "w"), indent=1)

        nom36 = [(((1 << (30 + j)) + 1) // 3) & fl.MASK61 for j in range(36)]
        rec("A36 (Astra read-out)", w, 36, nom36)
        c, nom, R = fl.tower_ctrl(w, 1, 30)
        rec("L1_R32 tower", c, R, nom)
        del c
        c, nom, R = fl.tower_ctrl(w >> np.uint64(1), 1, 29)
        rec("L1_R31 tower", c, R, nom)
        del c, w
        gc.collect()
print("done", round(time.time() - t0, 1), "s")
