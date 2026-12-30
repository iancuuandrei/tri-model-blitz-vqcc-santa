import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from logic import factors

# Exact (v, u) bin care sets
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

def slice_table(mask_idx, in_names):
    keys = np.zeros(int(mask_idx.sum()), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm][mask_idx] << j
    mp = {}
    for k, val in zip(keys, bits["w21"][mask_idx]):
        mp[int(k)] = int(val)
    pts = sorted(mp.keys())
    m = len(pts); nin = len(in_names); one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(nin)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    return nin, m, one, cs, tt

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
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_best(cs, one, tt, n_null_samp=128, seed=1):
    n = len(cs)
    pairs = list(combinations(range(n), 2))
    all_cols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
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
    z = tt; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        a, b = basis[p]
        z ^= a; part ^= b
    off = 1 + n
    qnulls = [nv for nv in nulls if (nv >> off)]
    best = (symp_rank(n, pairs, part >> off), part)
    if len(qnulls) <= 10:
        for cm in range(1 << len(qnulls)):
            sol = part
            for bi in range(len(qnulls)):
                if (cm >> bi) & 1: sol ^= qnulls[bi]
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    else:
        rng = random.Random(seed)
        for _ in range(n_null_samp):
            sol = part
            for nv in qnulls:
                if rng.getrandbits(1): sol ^= nv
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    return best

def decode_quad(n, sol, names):
    pairs = list(combinations(range(n), 2))
    terms = []
    if sol & 1: terms.append(())
    for i in range(n):
        if (sol >> (1 + i)) & 1: terms.append((i,))
    for idx, (i, j) in enumerate(pairs):
        if (sol >> (1 + n + idx)) & 1: terms.append((i, j))
    lin, prods = factors(terms)
    def fmt(lst):
        return "^".join("1" if k < 0 else names[k] for k in lst) if lst else "0"
    parts = ([fmt(lin)] if lin else []) + [f"({fmt(a)})&({fmt(b)})" for a, b in prods]
    return " ^ ".join(parts)

in6 = ["q15","q16","q17","q18","q19","w20"]

# 1. Print exact Q(1,0) formula!
nin, m, one, cs, tt = slice_table((bits["q21"]==1)&(bits["q20"]==0), in6)
rk, sol = quad_best(cs, one, tt)
print(f"Q(1,0) (rank {rk}): {decode_quad(nin, sol, in6)}")

# 2. Check ALL 2-variable and 1-internal solutions for Q(1,1), Q(0,1), E(000), E(001)!
def eval_lin(cs, one, mask):
    res = one if (mask & 1) else 0
    m = mask >> 1; j = 0
    while m:
        if m & 1: res ^= cs[j]
        m >>= 1; j += 1
    return res

def fmt_lin(mask, names):
    parts = ["1"] if (mask & 1) else []
    for j, nm in enumerate(names):
        if (mask >> (j + 1)) & 1: parts.append(nm)
    return "^".join(parts) if parts else "0"

def find_1int_exact(label, mask_idx, names, target_rk=1, max_trials=5000):
    nin, m, one, cs, tt = slice_table(mask_idx, names)
    rng = random.Random(77)
    t0 = time.time()
    best = (99, None)
    # First try all pairs of single variables / 2-var sums (structured!)
    cand_masks = []
    for i in range(nin):
        cand_masks.append(1 << (i + 1))
        cand_masks.append(1 | (1 << (i + 1)))
    for i, j in combinations(range(nin), 2):
        cand_masks.append((1 << (i + 1)) | (1 << (j + 1)))
    # Try structured pairs first
    for idx_a in range(len(cand_masks)):
        ma = cand_masks[idx_a]
        va = eval_lin(cs, one, ma)
        for idx_b in range(idx_a + 1, len(cand_masks)):
            mb = cand_masks[idx_b]
            p = va & eval_lin(cs, one, mb)
            rk, sol = quad_best(cs + [p], one, tt, n_null_samp=16)
            if rk is not None and rk < best[0]:
                best = (rk, (ma, mb, sol))
                if rk <= target_rk:
                    print(f"  {label:12s} (structured, {time.time()-t0:.2f}s): m0=({fmt_lin(ma,names)})&({fmt_lin(mb,names)}), rk={rk}, F={decode_quad(nin+1, sol, names+['m0'])}")
                    return best
    # Then random
    for tr in range(max_trials):
        ma = rng.getrandbits(nin + 1)
        mb = rng.getrandbits(nin + 1)
        p = eval_lin(cs, one, ma) & eval_lin(cs, one, mb)
        rk, sol = quad_best(cs + [p], one, tt, n_null_samp=16)
        if rk is not None and rk < best[0]:
            best = (rk, (ma, mb, sol))
            if rk <= target_rk:
                print(f"  {label:12s} (rand {tr}, {time.time()-t0:.2f}s): m0=({fmt_lin(ma,names)})&({fmt_lin(mb,names)}), rk={rk}, F={decode_quad(nin+1, sol, names+['m0'])}")
                return best
    if best[1] is not None:
        ma, mb, sol = best[1]
        print(f"  {label:12s} (best, {time.time()-t0:.2f}s): m0=({fmt_lin(ma,names)})&({fmt_lin(mb,names)}), rk={best[0]}, F={decode_quad(nin+1, sol, names+['m0'])}")
    else:
        print(f"  {label:12s}: NOT found with 1 internal ({time.time()-t0:.2f}s)")
    return best

find_1int_exact("Q(1,1)", (bits["q21"]==1)&(bits["q20"]==1), in6, target_rk=1, max_trials=1000)
find_1int_exact("Q(0,1)", (bits["q21"]==0)&(bits["q20"]==1), in6, target_rk=1, max_trials=3000)
find_1int_exact("E(000)", (v_arr>>4)==0, ["q15","q16","q17","q18","w20"], target_rk=1, max_trials=1000)
find_1int_exact("E(001)", (v_arr>>4)==1, ["q15","q16","q17","q18","w20"], target_rk=1, max_trials=1000)

# 3. NOW CHECK Q(0,0) (57 cares on in6) WITH 2 INTERNAL ANDS USING STRUCTURED FIRST PRODUCT (FROM E(000) OR E(001))!
print("\n=== 3. Check Q(0,0) (57 cares) with 2 internal ANDs (structured!) ===")
nin, m, one, cs, tt = slice_table((bits["q21"]==0)&(bits["q20"]==0), in6)
# Wait: look at Q(0,0) ANF to see what degree-4 terms appear!
cols_all = []; names_all = []
for deg in range(5):
    for comb in combinations(range(nin), deg):
        vv = one
        for j in comb: vv &= cs[j]
        cols_all.append(vv); names_all.append(comb)
sol4 = solve(cols_all, tt)
deg4_terms = [tuple(in6[j] for j in names_all[i]) for i in range(len(cols_all)) if ((sol4>>i)&1) and len(names_all[i])==4]
deg3_terms = [tuple(in6[j] for j in names_all[i]) for i in range(len(cols_all)) if ((sol4>>i)&1) and len(names_all[i])==3]
print(f"  Q(0,0) deg-4 terms ({len(deg4_terms)}): {deg4_terms}")
print(f"  Q(0,0) deg-3 terms ({len(deg3_terms)}): {deg3_terms[:10]}")

# Try splitting Q(0,0) by ANY 1st product m0 (like q19 & L, or a pair of vars in deg4_terms), then 2nd product m1!
t0 = time.time()
rng = random.Random(99)
best00 = (99, None)
# Note: in Q(0,0), if m0 is a product from E(000) or E(001), or q19 & something, try it!
# Even better: check if Q(0,0) is solvable with 2 internal ANDs where m0 = q19 & L or L1 & L2!
# Wait: E(000) has 1 internal AND m_a(q15..18, w20) and E(001) has 1 internal AND m_b(q15..18, w20)!
# IF WE PUT m0 = m_a AND m1 = m_b (ONLY 2 INTERNAL ANDs!!), THEN ON BOTH q19=0 AND q19=1, Q(0,0) IS QUADRATIC IN (q15..18, w20, m0, m1)!!
# Wait: if Q(0,0) is quadratic on q19=0 AND quadratic on q19=1, it's DEGREE 3 in (q19, q15..18, w20, m0, m1) -> needs q19 multiplied by ONE product!
# Let's check directly with m0 = (q18 & q17) or similar, AND let's check what happens if we test Q(0,0) with 2 internal ANDs where m0 = (q19 ^ ...) & (...)!
# Actually, let's check ALL 2-internal ANDs where m0 is a 2-var product and m1 is linear*linear!
cands_m0 = []
for i, j in combinations(range(nin), 2):
    cands_m0.append((1<<(i+1), 1<<(j+1)))
for ma0, mb0 in cands_m0:
    p0 = eval_lin(cs, one, ma0) & eval_lin(cs, one, mb0)
    cs1 = cs + [p0]
    for _ in range(80):
        ma1 = rng.getrandbits(nin + 2)
        mb1 = rng.getrandbits(nin + 2)
        p1 = eval_lin(cs1, one, ma1) & eval_lin(cs1, one, mb1)
        rk, sol = quad_best(cs1 + [p1], one, tt, n_null_samp=8)
        if rk is not None and rk < best00[0]:
            best00 = (rk, (ma0, mb0, ma1, mb1, sol))
            print(f"  Q(0,0) 2-int HIT! rk={rk} (total={2+rk} T!) in {time.time()-t0:.2f}s")
print(f"  Q(0,0) 2-int final: best_rk={best00[0]} ({time.time()-t0:.2f}s)")
