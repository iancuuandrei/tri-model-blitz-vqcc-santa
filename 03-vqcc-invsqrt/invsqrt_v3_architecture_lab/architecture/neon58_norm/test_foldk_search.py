"""Fast search for rank-1 / rank-2 / shared-product formulas for FOLD_K reverse (on 28 vars) and END.class (on 30 vars)."""
import sys, time, random
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from scale import low_carries, _pack, PRE_FI, _fi_from_masks, projection, _mask_eval
from rare import cols
from prefix import compact, solve
from logic import factors

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre += low_carries(pre)  # 28 bits

def find_one_product(cols_list, target, trials=50000, seed=1):
    """Same algorithm as class_opt.one_product, returns (L0, A, B) masks or None."""
    xx, z, one = compact(cols_list, target)
    n = len(xx)
    rng = random.Random(seed)
    N_rows = one.bit_count()
    min_side = max(1, min(15, N_rows // 6))
    for trial in range(trials):
        w = rng.getrandbits(n)
        if not w:
            continue
        L = 0
        for i, vi in enumerate(xx):
            if (w >> i) & 1:
                L ^= vi
        c1 = (L & one).bit_count()
        if c1 < min_side or (N_rows - c1) < min_side:
            continue
        b0 = solve([one ^ L] + [vi & (one ^ L) for vi in xx], z & (one ^ L))
        if b0 is None:
            continue
        b1 = solve([L] + [vi & L for vi in xx], z & L)
        if b1 is None:
            continue
        return trial + 1, (b0, w << 1, b0 ^ b1)
    return None

def sub_cols(mask_rows, nvars=28):
    idx = np.flatnonzero(mask_rows)
    return [pre[j][idx] for j in range(nvars)]

# 1. Check k==8 on fi==1 (127 rows) using ALL 28 vars! (fusion36 only used 26 vars because it retired low[1], low[2]!)
fi = _fi_from_masks(28, PRE_FI)
fi_v = projection(pre, fi)
t0 = time.time()
res = find_one_product(sub_cols(fi_v == 1, 28), (k_orig[fi_v == 1] == 8).astype(int), trials=15000, seed=7)
print(f"k==8 on fi==1 (28 vars): {res} ({time.time()-t0:.2f}s)", flush=True)

# 2. Check if there is an ALTERNATIVE split fi' (affine or rank-1) on the 255 rows such that BOTH:
#    - on fi'==0, k==9 is rank-1 (or AFFINE!)
#    - on fi'==1, k==8 is rank-1 (or AFFINE!)
# WAIT A SECOND! Can fi' be AFFINE (0 T instead of 1 T for PRE_FI!!)?!
# Check if there exists an AFFINE hyperplane H on 28 vars that separates k==9 (12 rows) from k==8 (51 rows)!!
# Wait: earlier probe_foldk.py said: "k==9 on k>=8 (63 rows) (nvars=28): affine=NO"!
# So NO affine hyperplane separates all 12 k==9 rows from all 51 k==8 rows!
# What about separating k==9 from k==8 with a rank-1 quadratic fi' where k==8 on fi'==1 is RANK-1?!
# Even better: check if k>=8 on all 255 rows is rank-1!
t0 = time.time()
res2 = find_one_product(sub_cols(np.ones(255, dtype=bool), 28), (k_orig >= 8).astype(int), trials=10000, seed=11)
print(f"k>=8 on all 255 (28 vars): {res2} ({time.time()-t0:.2f}s)", flush=True)

# 3. Check if k==9 on all 255 rows is rank-1!
t0 = time.time()
res3 = find_one_product(sub_cols(np.ones(255, dtype=bool), 28), (k_orig == 9).astype(int), trials=10000, seed=13)
print(f"k==9 on all 255 (28 vars): {res3} ({time.time()-t0:.2f}s)", flush=True)

# 4. Check if k==8 on all 255 rows is rank-1!
t0 = time.time()
res4 = find_one_product(sub_cols(np.ones(255, dtype=bool), 28), (k_orig == 8).astype(int), trials=10000, seed=17)
print(f"k==8 on all 255 (28 vars): {res4} ({time.time()-t0:.2f}s)", flush=True)

# 5. Check exact rank of quadratic forms for k==8 on fi==1 (28 vars) and k>=8 on all 255 (28 vars)!
# Wait: if k==8 on fi==1 has a degree-2 solution, what is the MINIMUM SYMPLECTIC RANK of the quadratic form?!
# Let's check by inspecting the 28-var quadratic solution space!
def min_quad_rank_sample(mask_rows, target_bool, nvars=28, samples=2000):
    idx = np.flatnonzero(mask_rows)
    m = len(idx)
    bcols = [(1 << m) - 1] + [_pack(pre[j][idx]) for j in range(nvars)]
    pairs = [(i, j) for i in range(nvars) for j in range(i + 1, nvars)]
    all_cols = list(bcols) + [bcols[1 + i] & bcols[1 + j] for i, j in pairs]
    t_pk = _pack(target_bool[idx].astype(int))
    basis = {}
    nulls = []
    for j, w in enumerate(all_cols):
        mm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mm)
                break
            a, b = basis[p]
            w ^= a; mm ^= b
        else:
            nulls.append(mm)
    part = 0
    z = t_pk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        part ^= b; z ^= a
    offset = 1 + nvars
    def quad_rank(sol):
        qm = sol >> offset
        rows = [0] * nvars
        while qm:
            lsb = qm & -qm
            i, j = pairs[lsb.bit_length() - 1]
            rows[i] |= (1 << j)
            rows[j] |= (1 << i)
            qm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2
    # Wait: random linear combination in high-dim nullspace gives high rank!
    # Instead, greedy rank reduction over nulls (or alternating projection)!
    cur = part
    cur_rk = quad_rank(cur)
    rng = random.Random(42)
    # Try greedy single-null flips
    for _ in range(samples):
        nv = rng.choice(nulls)
        rk2 = quad_rank(cur ^ nv)
        if rk2 <= cur_rk:
            cur ^= nv; cur_rk = rk2
    return cur_rk, len(nulls)

print("Greedy quad rank (k==8 on fi==1, 28 vars):", min_quad_rank_sample(fi_v == 1, k_orig == 8, 28, 3000))
print("Greedy quad rank (k>=8 on all 255, 28 vars):", min_quad_rank_sample(np.ones(255, dtype=bool), k_orig >= 8, 28, 3000))
print("Greedy quad rank (k==9 on all 255, 28 vars):", min_quad_rank_sample(np.ones(255, dtype=bool), k_orig == 9, 28, 3000))
