import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve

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
    if t == 11:
        R12 = acc >> 12
        bits["r8"] = (R12 >> 8) & 1
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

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

def quad_rank_fast(cs, one, tt, rng, n_null_samp=64):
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
    if len(qnulls) <= 8:
        for cm in range(1 << len(qnulls)):
            sol = part
            for bi in range(len(qnulls)):
                if (cm >> bi) & 1: sol ^= qnulls[bi]
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    else:
        for _ in range(n_null_samp):
            sol = part
            for nv in qnulls:
                if rng.getrandbits(1): sol ^= nv
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]: best = (rk, sol)
    return best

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

def eval_lin(cs, one, mask):
    res = one if (mask & 1) else 0
    m = mask >> 1; j = 0
    while m:
        if m & 1: res ^= cs[j]
        m >>= 1; j += 1
    return res

def search_k_internal(label, mask_idx, in_names, k_int, trials=1500, seed=42):
    nin, m, one, cs, tt = slice_table(mask_idx, in_names)
    rng = random.Random(seed)
    t0 = time.time()
    best = (99, None)
    solv = 0
    # Wait: for structured inputs, bias linear forms to sparse combinations AND full random!
    for tr in range(trials):
        cur = list(cs)
        prods = []
        for s in range(k_int):
            nc = len(cur)
            if tr % 3 == 0:
                # Sparse (1..3 vars)
                ma = 0; mb = 0
                for _ in range(rng.randint(1, 3)): ma |= 1 << rng.randrange(nc + 1)
                for _ in range(rng.randint(1, 3)): mb |= 1 << rng.randrange(nc + 1)
            else:
                ma = rng.getrandbits(nc + 1)
                mb = rng.getrandbits(nc + 1)
            a = eval_lin(cur, one, ma)
            b = eval_lin(cur, one, mb)
            p = a & b
            cur.append(p)
            prods.append((ma, mb))
        rk, sol = quad_rank_fast(cur, one, tt, rng, n_null_samp=24)
        if rk is not None:
            solv += 1
            if rk < best[0]:
                best = (rk, (prods, sol))
                if rk <= 1:
                    break
    print(f"  {label:20s} (m={m:3d}, k_int={k_int}): solv={solv}/{tr+1}, best_quad_rk={best[0]} -> total={k_int+best[0]} T ({time.time()-t0:.2f}s)")
    return best

print("=== Search H_1 (q21=1, 86 cares), Q(0,0) (57 cares), Q(0,1) (49 cares), Q(1,1) (42 cares), H_0 (106 cares) ===")
in6 = ["q15","q16","q17","q18","q19","w20"]
in7 = ["q15","q16","q17","q18","q19","q20","w20"]
search_k_internal("Q(1,0) k=0", (bits["q21"]==1)&(bits["q20"]==0), in6, 0, trials=1)
search_k_internal("Q(1,1) k=1", (bits["q21"]==1)&(bits["q20"]==1), in6, 1, trials=800)
search_k_internal("Q(0,1) k=1", (bits["q21"]==0)&(bits["q20"]==1), in6, 1, trials=1500)
search_k_internal("Q(0,0) k=2", (bits["q21"]==0)&(bits["q20"]==0), in6, 2, trials=1500)
search_k_internal("H_1(q21=1) k=1", (bits["q21"]==1), in7, 1, trials=1000)
search_k_internal("H_1(q21=1) k=2", (bits["q21"]==1), in7, 2, trials=1500)
search_k_internal("H_0(q21=0) k=2", (bits["q21"]==0), in7, 2, trials=1500)
search_k_internal("H_0(q21=0) k=3", (bits["q21"]==0), in7, 3, trials=1500)
search_k_internal("q20=1 k=2", (bits["q20"]==1), ["q15","q16","q17","q18","q19","q21","w20"], 2, trials=1500)
search_k_internal("q20=0 k=2", (bits["q20"]==0), ["q15","q16","q17","q18","q19","q21","w20"], 2, trials=1500)
