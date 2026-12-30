import os, sys
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
import reduced

# Check exact care-set size & min GF(2) degree of SPEC[16], SPEC[15], SPEC[14], SPEC[13]
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def check_spec(t, in_names, y_arr):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, y_arr):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys()); m = len(pts); n = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    cols_all = []
    for deg in range(n + 1):
        for comb in combinations(range(n), deg):
            vv = one
            for j in comb: vv &= cs[j]
            cols_all.append(vv)
        if solve(cols_all, tt) is not None:
            print(f"  SPEC[{t}] (cur {3 + reduced.SPEC[t][8]} T): n={n}, cares={m:3d}, min_deg={deg}")
            break

check_spec(16, ["q18","q19","q20","q21","w21"], bits["w25"])
check_spec(15, ["q17","q18","q19","q20","q21","w21"], bits["w24"] ^ bits["w25"])
check_spec(14, ["q17","q18","q19","q20","q21","w21"], bits["w23"] ^ bits["w24"])
check_spec(13, ["q17","q18","q19","q20","q21","w21"], bits["w22"] ^ bits["w23"])
check_spec(12, ["q16","q17","q18","q19","q20","q21","w21"], bits["w22"])
