import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from logic import factors

# Build exact (v, u) bin care sets (superset of full 3,133,452 domain)
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    if t == 11:
        R12 = acc >> 12
        bits["r8"] = (R12 >> 8) & 1
        bits["r7"] = (R12 >> 7) & 1
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def get_table(in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, bits[out_name]):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys())
    m = len(pts)
    n = len(in_names)
    one = (1 << m) - 1
    cols = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(n)]
    tgt = sum(mp[pt] << i for i, pt in enumerate(pts))
    return n, m, one, cols, tgt

def symp_rank(n, pair_idx, qmask):
    rows = [0] * n
    mm = qmask
    while mm:
        lsb = mm & -mm
        idx = lsb.bit_length() - 1
        i, j = pair_idx[idx]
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

def quad_solvable_and_rank(cols, one, tgt, null_trials=64, rng=None):
    """Check if tgt is quadratic in cols; if so, minimize symplectic rank."""
    n = len(cols)
    pairs = list(combinations(range(n), 2))
    all_cols = [one] + cols + [cols[i] & cols[j] for i, j in pairs]
    basis = {}
    nulls = []
    for idx, w in enumerate(all_cols):
        m = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = tgt
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None, len(nulls)
        a, b = basis[p]
        z ^= a; part ^= b
    off = 1 + n
    best_r = symp_rank(n, pairs, part >> off)
    best_sol = part
    if nulls:
        # Greedy local search + random restarts over nullspace to minimize symplectic rank!
        # First filter nulls that affect qmask
        qnulls = [nv for nv in nulls if (nv >> off)]
        if rng is None: rng = random.Random(42)
        for restart in range(null_trials):
            cur = part if restart == 0 else best_sol
            if restart > 0 and qnulls:
                for _ in range(min(4, len(qnulls))):
                    cur ^= qnulls[rng.randrange(len(qnulls))]
            cur_r = symp_rank(n, pairs, cur >> off)
            # Coordinate descent over qnulls
            improved = True
            while improved and cur_r > 1:
                improved = False
                for nv in qnulls:
                    r2 = symp_rank(n, pairs, (cur ^ nv) >> off)
                    if r2 < cur_r:
                        cur ^= nv; cur_r = r2; improved = True
            if cur_r < best_r:
                best_r = cur_r; best_sol = cur
    return best_r, best_sol, len(nulls)

# ------------------------------------------------------------------
# TEST 1: q18 (96 care states on 7 inputs) with 2 internal ANDs (ZERO uncompute!)
# Currently restore18 = 6.5 T (3 internal + 3 output + 0.5 CANDC).
# Can we get 2 internal + 3 output = 5.0 T, or 2 internal + 4 output = 6.0 T?!
# ------------------------------------------------------------------
print("=== TEST 1: q18 (7 inputs, 96 care states) ===")
n18, m18, one18, cols18, tgt18 = get_table(["q17","w20","w21","w22","w23","w24","w25"], "q18")
r0, _, _ = quad_solvable_and_rank(cols18, one18, tgt18, null_trials=4)
print(f"  0 internal: quad_rank={r0}")

def eval_lin(cols, one, mask):
    res = one if (mask & 1) else 0
    m = mask >> 1
    j = 0
    while m:
        if m & 1: res ^= cols[j]
        m >>= 1; j += 1
    return res

rng = random.Random(101)
t0 = time.time()
best_q18_2 = (99, None)
# Check how often 2 internal ANDs make q18 quadratic!
solv2 = 0
for trial in range(400):
    c1 = list(cols18)
    # m0 = L0a & L0b
    a0 = eval_lin(c1, one18, rng.getrandbits(len(c1) + 1))
    b0 = eval_lin(c1, one18, rng.getrandbits(len(c1) + 1))
    m0 = a0 & b0
    c1.append(m0)
    a1 = eval_lin(c1, one18, rng.getrandbits(len(c1) + 1))
    b1 = eval_lin(c1, one18, rng.getrandbits(len(c1) + 1))
    m1 = a1 & b1
    c1.append(m1)
    rk, sol, nn = quad_solvable_and_rank(c1, one18, tgt18, null_trials=8, rng=rng)
    if rk is not None:
        solv2 += 1
        if rk < best_q18_2[0]:
            best_q18_2 = (rk, (trial, nn))
print(f"  q18 with 2 random internal ANDs (400 trials, {time.time()-t0:.2f}s): solvable={solv2}/400, best_rank={best_q18_2}")

# Also test q18 with 2 internal ANDs on 8 inputs (+w19) and 3 independent quadratic ANDs?
# Wait: with 2 free wires (a, b), if we use 3 internal ANDs WITHOUT CANDC, can we?
# Remember shear.py had 3 internal ANDs (a=m0, b=m0^m1(x,a), a'=m0^m2'(x,b)), and ONLY paid 0.5 T CANDC because m1 depended on a!
# If m1 does NOT depend on a (i.e. m1(x) is quadratic in x!), then:
#   a = m0(x) [1 T], b = m1(x) [1 T], c.cx(a, b) -> b = m0^m1, a ^= m2'(x, b) [1 T]
#   HMR(a) -> 0 T (m0(x) ^ m2'(x, b) is quadratic in (x, b)!)
#   HMR(b) -> 0 T (m0(x) ^ m1(x) is quadratic in x!!)
# TOTAL COST = 3 + r WITH ZERO CANDC!! If r = 3 -> 6.0 T (saves 0.5 T immediately!!)! If r = 2 -> 5.0 T (saves 1.5 T!!)!
print("\n=== TEST 1B: q18 with 3 internal ANDs (m0(x), m1(x) independent -> ZERO CANDC!) ===")
t0 = time.time()
best_q18_3 = (99, None)
solv3 = 0
for trial in range(500):
    c1 = list(cols18)
    m0_l = (rng.getrandbits(n18 + 1), rng.getrandbits(n18 + 1))
    m1_l = (rng.getrandbits(n18 + 1), rng.getrandbits(n18 + 1))
    m0 = eval_lin(c1, one18, m0_l[0]) & eval_lin(c1, one18, m0_l[1])
    m1 = eval_lin(c1, one18, m1_l[0]) & eval_lin(c1, one18, m1_l[1])
    b_val = m0 ^ m1
    c_b = c1 + [b_val]
    m2_l = (rng.getrandbits(n18 + 2), rng.getrandbits(n18 + 2))
    m2p = eval_lin(c_b, one18, m2_l[0]) & eval_lin(c_b, one18, m2_l[1])
    a_val = m0 ^ m2p
    c_fin = c1 + [b_val, a_val]
    rk, sol, nn = quad_solvable_and_rank(c_fin, one18, tgt18, null_trials=12, rng=rng)
    if rk is not None:
        solv3 += 1
        if rk < best_q18_3[0]:
            best_q18_3 = (rk, (trial, m0_l, m1_l, m2_l, sol, nn))
print(f"  q18 zero-CANDC 3-internal (500 trials, {time.time()-t0:.2f}s): solvable={solv3}/500, best_rank={best_q18_3[0]} (total={3+best_q18_3[0]} T!)")

# ------------------------------------------------------------------
# TEST 2: w21 (192 care states on 8 inputs: q15..q21, w20)
# We have THREE CLEAN ANCILLAS (a, b, c) at t=12 reverse!
# Schema: a = m0(x), b = m1(x, a), c = m2(x, a, b) -> ZERO UNCOMPUTE COST!
# Total cost = 3 + r (or 4 + r with 1 overwrite + 0.5 T CANDC)!
# ------------------------------------------------------------------
print("\n=== TEST 2: w21 (8 inputs q15..q21+w20, 192 care states; and 9 inputs +r8, 256 care states) ===")
nw, mw, onew, colsw, tgtw = get_table(["q15","q16","q17","q18","q19","q20","q21","w20"], "w21")
print(f"  w21 (8 inputs): m={mw}")
# How many quadratic monomials exist on 8 + k variables?
# k=3 -> 11 vars -> 1 + 11 + 55 = 67 cols (way < 192!).
# Wait: 192 care states is WAY larger than 67!
# Let's check: how many variables/products until quadratic becomes solvable, OR what is the ANF of w21?!
# Check exact ANF of w21!
for name, ins in [
    ("w21(v,w20)", ["q15","q16","q17","q18","q19","q20","q21","w20"]),
    ("w21(v,w20,r8)", ["q15","q16","q17","q18","q19","q20","q21","w20","r8"]),
    ("w21(v,w20,r8,r7)", ["q15","q16","q17","q18","q19","q20","q21","w20","r8","r7"]),
]:
    nn, mm, oo, cc, tt = get_table(ins, "w21")
    # Count terms of each degree in shortest-degree ANF
    cols_all = []
    degs = []
    for deg in range(nn + 1):
        for comb in combinations(range(nn), deg):
            v = oo
            for j in comb: v &= cc[j]
            cols_all.append(v); degs.append(deg)
        sol = solve(cols_all, tt)
        if sol is not None:
            cnt = {}
            for idx in range(len(cols_all)):
                if (sol >> idx) & 1:
                    cnt[degs[idx]] = cnt.get(degs[idx], 0) + 1
            print(f"  {name:20s}: m={mm:3d}, min_deg={deg}, term_counts_by_deg={cnt}")
            break

# Test 2B: What if we split w21 by w20 (or by top bits of v)?
# Remember w21 = b1(v) ^ (b0(v) & ~w20)!
# How many terms / products does b1(v) and b0(v) take on 7 bits?!
# Wait: b1(v) is a 7-bit Boolean function (128 inputs, some don't-cares!).
# Let's check exact min_deg of f0(v) and f1(v) (w21 when w20=0 and w20=1)!
for w20_val in (0, 1):
    mask = (bits["w20"] == w20_val)
    mp = {}
    for vv, b21 in zip(v_arr[mask], bits["w21"][mask]):
        mp[int(vv)] = int(b21)
    pts = sorted(mp.keys())
    oo = (1 << len(pts)) - 1
    cc = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(7)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    cols_all = []
    for deg in range(8):
        for comb in combinations(range(7), deg):
            vv = oo
            for j in comb: vv &= cc[j]
            cols_all.append(vv)
        sol = solve(cols_all, tt)
        if sol is not None:
            print(f"  w21|_{{w20={w20_val}}} on 7 bits (v): cares={len(pts)}, min_deg={deg}")
            break
