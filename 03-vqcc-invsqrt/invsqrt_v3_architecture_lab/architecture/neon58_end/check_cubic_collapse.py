import os, sys
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack, POST_Q1, POST_Q2_STUMP, _fi_from_masks, projection

# 1. Check restore18's cubic phase debt on the 96 bin care states (and with extra live wires!)
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 7, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

x18 = [bits[nm] for nm in ["q17","w20","w21","w22","w23","w24","w25"]]
m0 = (x18[0] ^ x18[1] ^ x18[3] ^ x18[5]) & x18[4]
m1 = (x18[0] ^ x18[1] ^ x18[2] ^ x18[4] ^ x18[6] ^ m0) & (x18[5] ^ x18[6])
b_val = m0 ^ m1
cubic = m0 & (x18[5] ^ x18[6])

for label, in_names in [
    ("7 vars (q17,w20..25)", ["q17","w20","w21","w22","w23","w24","w25"]),
    ("8 vars (+w19)", ["q17","w19","w20","w21","w22","w23","w24","w25"]),
    ("9 vars (+q16,w19)", ["q16","q17","w19","w20","w21","w22","w23","w24","w25"]),
    ("10 vars (+q15,q16,w19)", ["q15","q16","q17","w19","w20","w21","w22","w23","w24","w25"]),
    ("10 vars (+q18,w19,q16)", ["q16","q17","q18","w19","w20","w21","w22","w23","w24","w25"]),
    ("8 vars (+q18!)", ["q17","q18","w20","w21","w22","w23","w24","w25"]),
]:
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, cubic):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys()); m = len(pts); n = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    pairs = list(combinations(range(n), 2))
    qcols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    sol = solve(qcols, tt)
    print(f"  restore18 cubic on {label:26s} (cares={m:3d}): QUADRATIC? {sol is not None}!!")
    if sol is not None:
        print(f"    JACKPOT!! SOL={sol}")

# WAIT A SECOND!! CHECK +q18 ON b_val TOO!!
# AT THE TIME g = hmr(b) IS EXECUTED IN restore18, target (= q18!!) HAS ALREADY BEEN COMPUTED!!
# OH!! MY!! LIVING!! GOD!!
# q18 IS LIVE ON A WIRE WHEN g = hmr(b) RUNS!!
# CHECK IF cubic (AND b_val!) IS QUADRATIC IN (q17, q18, w20, w21, w22, w23, w24, w25)!!
print("\n=== CHECKING b_val (m0 ^ m1) WITH q18 ALREADY COMPUTED! ===")
for label, in_names in [
    ("q18 + (q17,w20..25)", ["q17","q18","w20","w21","w22","w23","w24","w25"]),
    ("q18 + (q17,w19..25)", ["q17","q18","w19","w20","w21","w22","w23","w24","w25"]),
    ("q18 + (q16,q17,w20..25)", ["q16","q17","q18","w20","w21","w22","w23","w24","w25"]),
    ("q18 + q19 + (q17,w20..25)", ["q17","q18","q19","w20","w21","w22","w23","w24","w25"]),
    ("q18 + q19 + q20 + (q17,w20..25)", ["q17","q18","q19","q20","w20","w21","w22","w23","w24","w25"]),
]:
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, b_val):
        mp[int(k)] = int(val)
    pts = sorted(mp.keys()); m = len(pts); n = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    pairs = list(combinations(range(n), 2))
    qcols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    sol = solve(qcols, tt)
    print(f"  b_val on {label:34s} (cares={m:3d}): QUADRATIC? {sol is not None}!!")
    if sol is not None:
        print("    MEGA JACKPOT!! PURE CLIFFORD CZs!! ZERO TOFFOLIS!! (-0.5 T IMMEDIATELY!!)")

# 2. Check settle_seven: is POST_Q1 affine on k==7 (x=64..255)?
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)
q1_val = projection(post, _fi_from_masks(len(post), POST_Q1))
# Restrict to x=64..255 (indices 63..254, 192 rows)
post7 = [_pack(w[63:]) for w in post]
q1_7 = _pack(q1_val[63:])
sol7 = solve([(1 << 192) - 1] + post7, q1_7)
print(f"\n  POST_Q1 affine on k==7 (x=64..255)? {sol7 is not None}")
