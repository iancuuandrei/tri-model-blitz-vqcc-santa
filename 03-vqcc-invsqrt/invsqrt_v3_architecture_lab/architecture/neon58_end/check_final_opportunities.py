import os, sys, time, random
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
bits["q20_m0"] = (bits["q18"] ^ bits["w24"] ^ bits["w25"]) & (bits["q19"] ^ bits["w24"])

def test_quad_safe(label, names, target_arr):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(names):
        keys |= bits[nm] << j
    mp = {}
    conf = 0
    for k, val in zip(keys, target_arr):
        k = int(k); val = int(val)
        if k in mp and mp[k] != val:
            conf += 1
        mp[k] = val
    if conf:
        print(f"  {label:46s}: NOT DETERMINED (conflicts={conf})")
        return None
    pts = sorted(mp.keys()); m = len(pts); n = len(names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    pairs = list(combinations(range(n), 2))
    qcols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    sol = solve(qcols, tt)
    print(f"  {label:46s} (cares={m:3d}): QUADRATIC? {sol is not None}")
    if sol is not None:
        terms = []
        if sol & 1: terms.append(())
        for i in range(n):
            if (sol >> (1 + i)) & 1: terms.append((i,))
        for idx, (i, j) in enumerate(pairs):
            if (sol >> (1 + n + idx)) & 1: terms.append((i, j))
        lin, prods = factors(terms)
        print(f"    JACKPOT!! rank={len(prods)}, lin={lin}, prods={prods}")
        return names, lin, prods
    return None

print("=== 1. Check delayed HMR(b) of restore18 at end of restore / BM_HEAD ===")
test_quad_safe("b_val at end (q16..q21, w20,21,23,24)", ["q16","q17","q18","q19","q20","q21","w20","w21","w23","w24"], b_val)
test_quad_safe("b_val at end (q15..q21, w20,21,23,24)", ["q15","q16","q17","q18","q19","q20","q21","w20","w21","w23","w24"], b_val)
test_quad_safe("b_val at j=2 (q16..q20, w20,21,23..25,q20_m0)", ["q16","q17","q18","q19","q20","w20","w21","w23","w24","w25","q20_m0"], b_val)
test_quad_safe("cubic at end (q16..q21, w20,21,23,24)", ["q16","q17","q18","q19","q20","q21","w20","w21","w23","w24"], cubic)
test_quad_safe("cubic at BM_HEAD (q16..q21, w20,21,22)", ["q16","q17","q18","q19","q20","q21","w20","w21","w22"], cubic)
test_quad_safe("b_val at BM_HEAD (q16..q21, w20,21,22)", ["q16","q17","q18","q19","q20","q21","w20","w21","w22"], b_val)

# Also check: at end of restore (before HMR(w) and HMR(z)), w24=w and w23=z and q16..q21 are ALL LIVE!
# What about b_val on (q16..q21, w20, w21, w22, w23, w24)? (No, w22 was measured at j=1.)
# WAIT A SECOND! What if we swap the order of j=1 and j=2? No, j=2 needs q19.
# What if in j=1 we DON'T measure w22 until after paying g? No, j=1 overwrites w22 with q19.
# WAIT: What about b_val on (q16..q21, w20, w21, w23, w24) WITH w25? (w25 = 1^q21^(q20&w24), live BEFORE c.ccx(M[1], w, M[0])!)
test_quad_safe("b_val pre-q21 (q16..q20, w20,21,23,24,25)", ["q16","q17","q18","q19","q20","w20","w21","w23","w24","w25"], b_val)
test_quad_safe("cubic pre-q21 (q16..q20, w20,21,23,24,25)", ["q16","q17","q18","q19","q20","w20","w21","w23","w24","w25"], cubic)

print("\n=== 2. Check telescoping w21 cascades: can Q(1,1)^Q(1,0) or Q(0,1)^H1 or E001^E000 collapse?! ===")
def symp_rank(n, pairs, qmask):
    rows = [0] * n
    mm = qmask
    while mm:
        lsb = mm & -mm
        i, j = pairs[lsb.bit_length() - 1]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs: pivs[p] = rw; break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_rk(cs, one, tt):
    n = len(cs); pairs = list(combinations(range(n), 2))
    ac = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    basis = {}; nulls = []
    for idx, w in enumerate(ac):
        m = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = (w, m); break
            a, b = basis[p]; w ^= a; m ^= b
        else: nulls.append(m)
    z = tt; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None
        a, b = basis[p]; z ^= a; part ^= b
    off = 1 + n
    qnulls = [nv for nv in nulls if (nv >> off)]
    best = symp_rank(n, pairs, part >> off)
    rng = random.Random(3)
    for _ in range(32):
        sol = part
        for nv in qnulls:
            if rng.getrandbits(1): sol ^= nv
        rk = symp_rank(n, pairs, sol >> off)
        if rk < best: best = rk
    return best

# Subtract Q(1,0) = q17^q18^q19^w20 ^ (q16^w20)&(q18^w20) from w21!
F10 = bits["q17"] ^ bits["q18"] ^ bits["q19"] ^ bits["w20"] ^ ((bits["q16"] ^ bits["w20"]) & (bits["q18"] ^ bits["w20"]))
rem1 = bits["w21"] ^ F10
in6 = ["q15","q16","q17","q18","q19","w20"]
for name, msk in [
    ("rem1 on Q(1,0)", (bits["q21"]==1)&(bits["q20"]==0)),
    ("rem1 on Q(1,1)", (bits["q21"]==1)&(bits["q20"]==1)),
    ("rem1 on Q(0,1)", (bits["q21"]==0)&(bits["q20"]==1)),
    ("rem1 on E(000)", (v_arr>>4)==0),
    ("rem1 on E(001)", (v_arr>>4)==1),
]:
    keys = np.zeros(int(msk.sum()), dtype=np.int64)
    for j, nm in enumerate(in6): keys |= bits[nm][msk] << j
    mp = {int(k): int(val) for k, val in zip(keys, rem1[msk])}
    pts = sorted(mp.keys()); mm = len(pts); one = (1 << mm) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(6)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    rk = quad_rk(cs, one, tt)
    print(f"  {name:18s}: cares={mm:2d}, quad_rk={rk}")

# Check exact cost of the 2-level E(000), E(001) difference!
# E(000): m0 = q17&q18, F = q15^q16^w20^m0 ^ (q15^m0)&(w20^m0)
F000 = bits["q15"] ^ bits["q16"] ^ bits["w20"] ^ (bits["q17"]&bits["q18"]) ^ ((bits["q15"]^(bits["q17"]&bits["q18"])) & (bits["w20"]^(bits["q17"]&bits["q18"])))
rem001 = bits["w21"] ^ F000
msk = (v_arr >> 4) == 1
in5 = ["q15","q16","q17","q18","w20"]
keys = np.zeros(int(msk.sum()), dtype=np.int64)
for j, nm in enumerate(in5): keys |= bits[nm][msk] << j
mp = {int(k): int(val) for k, val in zip(keys, rem001[msk])}
pts = sorted(mp.keys()); mm = len(pts); one = (1 << mm) - 1
cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(5)]
tt = sum(mp[pt] << i for i, pt in enumerate(pts))
print(f"  E(001)^E(000)     : cares={mm:2d}, quad_rk={quad_rk(cs, one, tt)}")
