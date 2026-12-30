import os, sys, json
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
import invsqrt_fc_narrow as NW
from core import Tape
from oracle import config, words
from router import route
from scale import specs, cols, projection, _mask_eval
from folded import correction

print("=== 1. NW.plan(L, C) table ===")
for L in range(1, 9):
    row = [f"L={L}:"]
    for C in range(2, 7):
        mv, cst = NW.plan(L, C)
        row.append(f"C={C}:{cst}")
    print("  ".join(row))

print("\n=== 2. Router profile ===")
from build import make
coef = config("root")
coef.setdefault("complement", False)
# Re-run endpoint with router profile
from front import front_start, div1, div2
from scale import saturate, unscale
from folded import h1
from bm import mainstage
from endpoint import recode

c = Tape(36)
c.variant = "root"
F, d, v = front_start(c)
D = div1(c, d, v)
F = saturate(c, F, D, v)
P = div2(c, D, v)
U = h1(c, P)
reg, finish = mainstage(c, U, v, F, coef)
word, restore = recode(c, v, reg)
flags, close = unscale(c, F, word, v, reg[:2])
prof = [("start", c.toffolis_exp())]
k9 = route(c, flags, word, coef, profile=prof)
for (n0, t0), (n1, t1) in zip(prof, prof[1:]):
    print(f"  router {n0:15s} -> {n1:15s}: {t1 - t0:6.3f} T")
print(f"  router total: {prof[-1][1] - prof[0][1]:.3f} T")

print("\n=== 3. Exact care-set sizes for prefix/recode/restore and w21 at t=12 ===")
# Full-domain scan over (v, u) bins as in verify_logic.py
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 8, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def check_func(in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    vals = bits[out_name]
    mp = {}
    bad = 0
    for k, val in zip(keys, vals):
        k = int(k); val = int(val)
        if k in mp and mp[k] != val:
            bad += 1
        mp[k] = val
    print(f"  {out_name:4s} from {in_names}: distinct={len(mp)}, conflicts={bad}")

check_func(["q17","w20","w21","w22","w23","w24","w25"], "q18")
check_func(["q17","w19","w20","w21","w22","w23","w24","w25"], "q18")
check_func(["q18","w21","w22","w23","w24","w25"], "q19")
check_func(["q18","q19","w23","w24","w25"], "q20")
check_func(["q20","w24","w25"], "q21")
check_func(["w20","w21","w22","w23","w24","w25"], "q21")
check_func(["w20","w21","w22","w23","w24","w25"], "q20")
check_func(["w20","w21","w22","w23","w24","w25"], "q19")
check_func(["w20","w21","w22","w23","w24","w25"], "q18")
check_func(["q21","w21","w22","w23","w24","w25"], "q20")
check_func(["q21","q20","w21","w22","w23","w24","w25"], "q19")
check_func(["q21","q20","q19","w20","w21","w22","w23","w24","w25"], "q18")
check_func(["q21","q20","q19","q17","w20","w21","w22","w23","w24","w25"], "q18")
check_func(["q21","q20","q19","q18","q17","q16","q15","w20"], "w21")
check_func(["q21","q20","q19","q18","q17","q16","q15","w20","w19"], "w21")
