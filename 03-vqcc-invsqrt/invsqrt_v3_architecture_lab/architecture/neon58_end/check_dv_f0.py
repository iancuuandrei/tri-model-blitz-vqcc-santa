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
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    w_bit = (acc >= 0).astype(np.int64)
    if t == 12: w21_arr = w_bit
    if t == 11: w20_arr = w_bit
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

f0 = [None] * 128
f1 = [None] * 128
for vv, b20, b21 in zip(v_arr, w20_arr, w21_arr):
    if b20 == 0: f0[int(vv)] = int(b21)
    else: f1[int(vv)] = int(b21)

# d(v) = f0(v) ^ f1(v) on the 64 v's where both exist!
dv_pts = [v for v in range(128) if f0[v] is not None and f1[v] is not None]
dv_y = [f0[v] ^ f1[v] for v in dv_pts]
m = len(dv_pts); one = (1 << m) - 1
cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(dv_pts)) for j in range(7)]
tt = sum(val << i for i, val in enumerate(dv_y))

# Check min GF(2) degree of d(v) on 64 cares!
cols_all = []
for deg in range(8):
    for comb in combinations(range(7), deg):
        vv = one
        for j in comb: vv &= cs[j]
        cols_all.append(vv)
    if solve(cols_all, tt) is not None:
        print(f"d(v) (64 cares on 7 bits): min_deg = {deg}!!")
        break

# Check if d(v) is QUADRATIC!
pairs = list(combinations(range(7), 2))
qcols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
qsol = solve(qcols, tt)
print(f"d(v) quadratic? {qsol is not None}")

# Check d(v) with 1 internal AND!
rng = random.Random(42)
def eval_lin(cols, one_v, mask):
    res = one_v if (mask & 1) else 0
    mm = mask >> 1; j = 0
    while mm:
        if mm & 1: res ^= cols[j]
        mm >>= 1; j += 1
    return res

def symp_rank(n, pair_list, qmask):
    rows = [0] * n
    mm = qmask
    while mm:
        lsb = mm & -mm
        i, j = pair_list[lsb.bit_length() - 1]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_min_rk(cols, one_v, tgt_v):
    nn = len(cols)
    ps = list(combinations(range(nn), 2))
    ac = [one_v] + cols + [cols[i] & cols[j] for i, j in ps]
    basis = {}; nulls = []
    for idx, w in enumerate(ac):
        mm = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mm); break
            a, b = basis[p]; w ^= a; mm ^= b
        else:
            nulls.append(mm)
    z = tgt_v; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None, None
        a, b = basis[p]; z ^= a; part ^= b
    off = 1 + nn
    qnulls = [nv for nv in nulls if (nv >> off)]
    best = (symp_rank(nn, ps, part >> off), part)
    for _ in range(32):
        sol = part
        for nv in qnulls:
            if rng.getrandbits(1): sol ^= nv
        rk = symp_rank(nn, ps, sol >> off)
        if rk < best[0]: best = (rk, sol)
    return best

solv1 = 0; best1 = 99
for _ in range(500):
    p0 = eval_lin(cs, one, rng.getrandbits(8)) & eval_lin(cs, one, rng.getrandbits(8))
    rk, _ = quad_min_rk(cs + [p0], one, tt)
    if rk is not None:
        solv1 += 1
        if rk < best1: best1 = rk
print(f"d(v) with 1 internal AND (500 trials): solv={solv1}, best_rk={best1}")

# Also check d(v) with 2 internal ANDs!
solv2 = 0; best2 = 99
for _ in range(500):
    p0 = eval_lin(cs, one, rng.getrandbits(8)) & eval_lin(cs, one, rng.getrandbits(8))
    c1 = cs + [p0]
    p1 = eval_lin(c1, one, rng.getrandbits(9)) & eval_lin(c1, one, rng.getrandbits(9))
    rk, _ = quad_min_rk(c1 + [p1], one, tt)
    if rk is not None:
        solv2 += 1
        if rk < best2: best2 = rk
print(f"d(v) with 2 internal ANDs (500 trials): solv={solv2}, best_rk={best2}")

# Also check d(v) on halves q21=0 and q21=1!
for q21 in (0, 1):
    sub = [v for v in dv_pts if ((v >> 6) & 1) == q21]
    sy = [f0[v] ^ f1[v] for v in sub]
    sm = len(sub); sone = (1 << sm) - 1
    scs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(sub)) for j in range(6)]
    stt = sum(val << i for i, val in enumerate(sy))
    rk, _ = quad_min_rk(scs, sone, stt)
    print(f"d(v)|_{{q21={q21}}} (cares={sm}): quad_rk={rk}")
