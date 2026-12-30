import os, sys, time
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted

# 1. Check on (v, u) bins (exact superset of 3,133,452!)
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

def check_fn(label, in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    conf = 0
    for k, val in zip(keys, bits[out_name]):
        k = int(k); val = int(val)
        if k in mp and mp[k] != val: conf += 1
        mp[k] = val
    if conf:
        print(f"  {label:42s}: CONFLICTS={conf} (distinct={len(mp)})")
        return
    pts = sorted(mp.keys()); m = len(pts); n = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    cols_all = []
    for deg in range(min(n + 1, 7)):
        for comb in combinations(range(n), deg):
            vv = one
            for j in comb: vv &= cs[j]
            cols_all.append(vv)
        if solve(cols_all, tt) is not None:
            print(f"  {label:42s}: cares={m:3d}, min_deg={deg}!!")
            return
    print(f"  {label:42s}: cares={m:3d}, min_deg>=7")

print("=== 1. Check q17 and q18 without q17 on (v,u) bins! ===")
check_fn("q17 from (q16, w19..25)", ["q16","w19","w20","w21","w22","w23","w24","w25"], "q17")
check_fn("q17 from (q16, q18, w19..25)", ["q16","q18","w19","w20","w21","w22","w23","w24","w25"], "q17")
check_fn("q17 from (q16, q18..21, w19, w20)", ["q16","q18","q19","q20","q21","w19","w20"], "q17")
check_fn("q17 from (q16, q18..21, w19..21)", ["q16","q18","q19","q20","q21","w19","w20","w21"], "q17")
check_fn("q17 from (q15, q16, q18..21, w19..21)", ["q15","q16","q18","q19","q20","q21","w19","w20","w21"], "q17")
check_fn("q18 from (q16, w19..25) [NO q17!]", ["q16","w19","w20","w21","w22","w23","w24","w25"], "q18")
check_fn("q18 from (q16, w20..25) [NO q17!]", ["q16","w20","w21","w22","w23","w24","w25"], "q18")
check_fn("q18 from (q15, q16, w19..25) [NO q17!]", ["q15","q16","w19","w20","w21","w22","w23","w24","w25"], "q18")
check_fn("q18 from (q16, w18..25) [NO q17!]", ["q16","w18","w19","w20","w21","w22","w23","w24","w25"], "q18")

# Also check: what about q16 from (q15, w18..25) or q16 from (q15, q17..21, w18..20)?!
print("\n=== 2. Check q16 too! ===")
check_fn("q16 from (q15, w18..25)", ["q15","w18","w19","w20","w21","w22","w23","w24","w25"], "q16")
check_fn("q16 from (q15, q17..21, w18, w19)", ["q15","q17","q18","q19","q20","q21","w18","w19"], "q16")
check_fn("q16 from (q15, q17..21, w18..20)", ["q15","q17","q18","q19","q20","q21","w18","w19","w20"], "q16")
check_fn("q16 from (q15, q17, w18..25)", ["q15","q17","w18","w19","w20","w21","w22","w23","w24","w25"], "q16")
