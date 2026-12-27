# SPDX-License-Identifier: Apache-2.0
"""EXP 3 - Remainder-Parked Scale (RPS): full-domain precision price.

The numerator N is produced as a multiple of 2^p (p = 1 or 2: HO/DIV2 simply do not produce
the low wires) and p scale bits are written on those wires, so MAIN divides N' = N_hi + passenger.
The passenger perturbs the quotient by passenger/8 of the tolerance (exactly, for every d), and
N_hi costs +-2^(p-1) N-LSB of rounding.  This script measures what that costs in LP margin /
rotation charge on ALL 3,133,452 inputs, for three upstream error models:
    e = 0   ideal rounded numerator (exact DIV1/DIV2/HO)
    e = 2   uniform +-2 N-LSB upstream error
    e = 3   uniform +-3 N-LSB upstream error (the measured m=6 DD HO class, [-3,+3])
Usage: python exp3_rps_lp.py [m ...] [--lean] [--e 0,2,3] [--cfg base,rps1,rps2]
(--lean: one passenger map per RPS level; the margin is map independent because every map
 has passenger 0 on the binding class k = 0 - measured on the full m=7, e=0 grid.)
"""
import gc
import json
import sys
import time

import numpy as np

import lab

t0 = time.time()
tgt, tol = lab.load_reference()
lp = lab.AngleLP(tgt, tol)
del tol
x = lab.all_x()
k, n = lab.normalize(x)
NX = len(x)
del x

l = np.where(k >= 8, 3, k & 3).astype(np.int8)
h = (k >= 4).astype(np.int8)
l0, l1 = l & 1, l >> 1
MAPS1 = {"h": h, "l1": l1, "l0": l0}
MAPS2 = {"b0=l1,b1=h": l1 + 2 * h, "b0=l0,b1=l1": l0 + 2 * l1, "b0=h,b1=l1": h + 2 * l1}

args = sys.argv[1:]
LEAN = "--lean" in args
ES = (0.0, 2.0, 3.0)
if "--e" in args:
    ES = tuple(float(v) for v in args[args.index("--e") + 1].split(","))
    del args[args.index("--e"):args.index("--e") + 2]
CFG = ("base", "rps1", "rps2")
if "--cfg" in args:
    CFG = tuple(args[args.index("--cfg") + 1].split(","))
    del args[args.index("--cfg"):args.index("--cfg") + 2]
ms = [int(a) for a in args if not a.startswith("--")] or [7, 6]
if LEAN:
    MAPS1 = {"h": h}
    MAPS2 = {"b0=l1,b1=h": l1 + 2 * h}
out = {}
for m in ms:
    d, c, delta = lab.root_centre(n, m)
    Nr = lab.ideal_numerator(n, c)
    del c, delta
    top = 25 - m
    cap = (d << (top + 1)) - 4
    rng = np.random.default_rng(2026)
    u = rng.uniform(-1.0, 1.0, size=NX).astype(np.float32)
    gc.collect()

    def run(tag, N, rots=(33, 32)):
        for attempt in range(20):                 # the box is shared: retry on memory pressure
            try:
                y = lab.main_div(N, d, m, "v30")
                assert int(y.min()) >= 1 << 25 and int(y.max()) < 1 << 26
                W = lab.word(y, k)
                del y
                for nr in rots:
                    if f"m{m}|{tag}|{nr}" in out:
                        continue
                    r = lp.solve(W, nr, False)
                    print(f"m={m} {tag:34s}", lab.fmt(r), flush=True)
                    out[f"m{m}|{tag}|{nr}"] = r
                del W
                gc.collect()
                return
            except MemoryError:
                gc.collect()
                print("   (MemoryError - waiting 30 s)", flush=True)
                time.sleep(30)
        raise MemoryError(tag)

    for e in ES:
        Nn = Nr + e * u
        if "base" in CFG:
            run(f"e={e:.0f} base (20-bit N)", np.minimum(np.rint(Nn).astype(np.int64), cap + 3))
        for name, p in (MAPS1.items() if "rps1" in CFG else ()):
            N = np.minimum(2 * np.floor((Nn + 1.0) / 2).astype(np.int64), cap) + p
            run(f"e={e:.0f} RPS-1 [{name}]", N)
        for name, p in (MAPS2.items() if "rps2" in CFG else ()):
            for off in ((2.0, 1.0) if (name == "b0=l1,b1=h" and not LEAN) else (2.0,)):
                N = np.minimum(4 * np.floor((Nn + off) / 4).astype(np.int64), cap) + p
                run(f"e={e:.0f} RPS-2 [{name}] off={off:.0f}", N)
        json.dump(out, open(lab.HERE / f"exp3_results_m{'_'.join(map(str, ms))}{'_lean' if LEAN else ''}_e{'-'.join(str(int(v)) for v in ES)}.json", "w"), indent=1)

print("done", round(time.time() - t0, 1), "s")
