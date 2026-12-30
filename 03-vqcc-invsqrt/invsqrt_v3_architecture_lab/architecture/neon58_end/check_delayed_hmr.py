import os, sys
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from logic import factors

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

x18 = [bits[nm] for nm in ["q17","w20","w21","w22","w23","w24","w25"]]
m0 = (x18[0] ^ x18[1] ^ x18[3] ^ x18[5]) & x18[4]
m1 = (x18[0] ^ x18[1] ^ x18[2] ^ x18[4] ^ x18[6] ^ m0) & (x18[5] ^ x18[6])
b_val = m0 ^ m1
cubic = m0 & (x18[5] ^ x18[6])

# Nonlinear wires naturally alive during restore()!
# Inside j=1 (q19), right after term(q) and term(t) (BEFORE cx(J,q), cx(J,t)):
bits["q19_A"] = bits["w24"] & (bits["w23"] ^ bits["w25"])
bits["q19_B"] = (bits["q18"] ^ bits["w21"] ^ bits["w22"] ^ bits["w23"] ^ bits["w24"]) & (bits["w22"] ^ bits["w23"] ^ bits["w25"])
# Inside j=2 (q20), m0 of q20:
bits["q20_m0"] = (bits["q18"] ^ bits["w24"] ^ bits["w25"]) & (bits["q19"] ^ bits["w24"])

def test_quad(label, names, target_arr):
    # Deduplicate on (q17, w20..w25) + extra
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, target_arr):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys()); m = len(pts); n = len(names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    pairs = list(combinations(range(n), 2))
    qcols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    sol = solve(qcols, tt)
    print(f"  {label:44s} (cares={m:3d}): QUADRATIC? {sol is not None}")
    if sol is not None:
        terms = []
        if sol & 1: terms.append(())
        for i in range(n):
            if (sol >> (1 + i)) & 1: terms.append((i,))
        for idx, (i, j) in enumerate(pairs):
            if (sol >> (1 + n + idx)) & 1: terms.append((i, j))
        lin, prods = factors(terms)
        print(f"    JACKPOT!! lin={lin}, prods={prods}")
        return names, lin, prods
    return None

print("=== Testing delayed HMR(b) of restore18 against wires alive in j=1, j=2, q21! ===")
test_quad("at j=1 (before cx J): +q19_A, q19_B", ["q17","q18","w20","w21","w22","w23","w24","w25","q19_A","q19_B"], b_val)
test_quad("at j=1 (after q19 on J): no w22, +q19,A,B", ["q17","q18","q19","w20","w21","w23","w24","w25","q19_A","q19_B"], b_val)
test_quad("at j=2 (with q20_m0, no w22)", ["q17","q18","q19","w20","w21","w23","w24","w25","q20_m0"], b_val)
test_quad("at end of restore (q17..q21, w20,21,23,24)", ["q17","q18","q19","q20","q21","w20","w21","w23","w24"], b_val)
test_quad("at end of restore (q17..q21, w20,21,23,24,25)", ["q17","q18","q19","q20","q21","w20","w21","w23","w24","w25"], b_val)
test_quad("at j=1 + q16, q15 + q19_A, q19_B", ["q15","q16","q17","q18","w20","w21","w22","w23","w24","w25","q19_A","q19_B"], b_val)
test_quad("at end of restore (q15..q21, w20,21,23,24)", ["q15","q16","q17","q18","q19","q20","q21","w20","w21","w23","w24"], b_val)
test_quad("at j=2 (q15..q20, w20,21,23,24,25, q20_m0)", ["q15","q16","q17","q18","q19","q20","w20","w21","w23","w24","w25","q20_m0"], b_val)

# ALSO check: in restore18 itself, is cubic = m0 & (w24 ^ w25) quadratic in ANY of those?!
print("\n=== Testing ONLY cubic = m0 & (w24 ^ w25) (since linear/quad part paid in j=0!) ===")
test_quad("cubic at j=1 (+q19_A, q19_B)", ["q17","q18","w20","w21","w22","w23","w24","w25","q19_A","q19_B"], cubic)
test_quad("cubic at end (q17..q21, w20,21,23,24)", ["q17","q18","q19","q20","q21","w20","w21","w23","w24"], cubic)
test_quad("cubic at j=2 (q17..q20, w20,21,23,24,25,m0)", ["q17","q18","q19","q20","w20","w21","w23","w24","w25","q20_m0"], cubic)
