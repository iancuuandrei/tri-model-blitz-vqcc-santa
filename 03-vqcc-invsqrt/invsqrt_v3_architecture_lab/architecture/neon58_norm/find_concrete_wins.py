"""Concrete search for IMMEDIATELY IMPLEMENTABLE Toffoli cuts on fusion36:
1. FOLD_K reverse (9.0 -> 8.0 or 7.0 T):
   Search general rank-1 PRE_FI = L0 ^ (A & B) (same 1 T!) separating k=9 (0) from k=8 (1)
   such that PRE_EIGHT on fi==1 (using ALL 28 vars!) becomes RANK-1 QUADRATIC (2 T instead of 3 T -> -1.0 T!!),
   AND check if PRE_NINE on fi==0 becomes AFFINE (1 T instead of 2 T -> another -1.0 T!!).
2. END.class (9.5 -> 8.0 T):
   Search general rank-1 POST_Q1 = L0 ^ (A & B) (same 1 T!) == 1 on all 63 k>=8 rows
   killing as many k=7 rows as possible so POST_Q2 becomes RANK-1 QUADRATIC (2.0 T instead of 3.5 T -> -1.5 T!!).
3. Reverse NORM (42.75 T):
   Check if ANY 1-to-2 switch tweak / reordering in routes[0] or routes[1] reduces 2.75 T HMR repairs
   OR reduces U[4..6] from 3 T to 2 T!
"""
import sys, time, random, json
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import low_carries, _pack, _mask_eval
from rare import cols
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128

pre_base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre = pre_base + low_carries(pre_base)  # 28 bits!
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits!

X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)    # 255 x 29
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)  # 255 x 31

def eval_pk(vec, cols_pk):
    res = 0; mm = vec
    while mm:
        lsb = mm & -mm
        res ^= cols_pk[lsb.bit_length() - 1]
        mm ^= lsb
    return res

def find_rank1_fast(M, rows_idx, tgt_bool, trials=8000, seed=1):
    """Find L0 ^ (A & B) == tgt_bool on rows_idx."""
    c_pk = [_pack(M[rows_idx, j]) for j in range(M.shape[1])]
    one = c_pk[0]
    xx = c_pk[1:]
    n = len(xx)
    z = _pack(tgt_bool[rows_idx].astype(int))
    aff = solve(c_pk, z)
    if aff is not None:
        return (0, aff, 0, 0)
    rng = random.Random(seed)
    for tr in range(trials):
        w = rng.getrandbits(n)
        if not w: continue
        L = eval_pk(w, xx)
        b0 = solve([one ^ L] + [vi & (one ^ L) for vi in xx], z & (one ^ L))
        if b0 is None: continue
        b1 = solve([L] + [vi & L for vi in xx], z & L)
        if b1 is None: continue
        return (tr + 1, b0, w << 1, b0 ^ b1)
    return None

# ==============================================================================
# 1. FOLD_K reverse: Find general PRE_FI = L0 ^ (A & B) on 28 vars with:
#    - fi == 0 on k==9 (12 rows), fi == 1 on k==8 (51 rows)
#    - MINIMAL number of k==7 rows on fi==1 (so k==8 on fi==1 becomes RANK-1 QUADRATIC!)
# HOW? Pick random A (28-bit)! On {k>=8, A==0}, solve L0 == [k==8] (only ~31 rows vs 29 cols!).
#      On {k>=8, A==1}, solve L1 == [k==8] (only ~32 rows vs 29 cols!).
#      Wait: when {k>=8, A==0} has <= 28 rows (or rank <= 28), L0 has FREE NULLSPACE!
#      Pick L0 in its affine space to MINIMIZE ones on {k==7, A==0}!
#      Pick L1 in its affine space to MINIMIZE ones on {k==7, A==1}!
#      Then fi = L0 ^ (A & (L0 ^ L1))!!
#      OH!! MY!! GOD!! THAT GIVES *HUNDREDS* OF SPARSE PRE_FI SOLUTIONS IN 1 SECOND!!
# ==============================================================================
def solve_all_affine(M_mat, rhs):
    """Return (part, nulls) over GF(2) for M_mat @ x == rhs."""
    R, C = M_mat.shape
    pivs = {}
    for r_i in range(R):
        vv = sum((1 << c) for c in range(C) if M_mat[r_i, c]) | (int(rhs[r_i]) << C)
        while vv & ((1 << C) - 1):
            p = (vv & ((1 << C) - 1)).bit_length() - 1
            if p not in pivs: pivs[p] = vv; break
            vv ^= pivs[p]
        else:
            if vv >> C: return None, []
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free_c = [c for c in range(C) if c not in pivs]
    part = sum((1 << p) for p, vv in pivs.items() if (vv >> C) & 1)
    nulls = [(1 << fc) | sum((1 << p) for p, vv in pivs.items() if (vv >> fc) & 1) for fc in free_c]
    return part, nulls

def search_sparse_fi(M, pos_hi, tgt_hi, pos_7, trials=15000, label="PRE_FI", seed=42):
    """Find L0 ^ (A & B) == tgt_hi on pos_hi with MINIMAL weight on pos_7!"""
    C = M.shape[1]
    n = C - 1
    cols_hi = [_pack(M[pos_hi, j]) for j in range(C)]
    cols_7 = [_pack(M[pos_7, j]) for j in range(C)]
    one_hi = cols_hi[0]
    one_7 = cols_7[0]
    rng = random.Random(seed)
    best = []
    for tr in range(trials):
        a = rng.getrandbits(n)
        if not a: continue
        A_hi = eval_pk(a << 1, cols_hi)
        c1 = A_hi.bit_count()
        c0 = len(pos_hi) - c1
        if c0 > C + 1 or c1 > C + 1: continue
        idx0 = [pos_hi[i] for i in range(len(pos_hi)) if not ((A_hi >> i) & 1)]
        idx1 = [pos_hi[i] for i in range(len(pos_hi)) if (A_hi >> i) & 1]
        p0, n0 = solve_all_affine(M[idx0], tgt_hi[idx0])
        if p0 is None: continue
        p1, n1 = solve_all_affine(M[idx1], tgt_hi[idx1])
        if p1 is None: continue
        # Minimize weight on pos_7!
        A_7 = eval_pk(a << 1, cols_7)
        notA_7 = one_7 ^ A_7
        # Greedy minimize L0 on notA_7
        l0 = p0; w0 = (eval_pk(l0, cols_7) & notA_7).bit_count()
        for nv in n0:
            w_try = (eval_pk(l0 ^ nv, cols_7) & notA_7).bit_count()
            if w_try < w0: l0 ^= nv; w0 = w_try
        # Also try a few random combos in n0
        for _ in range(min(32, 1 << len(n0))):
            cand = p0
            for nv in n0:
                if rng.getrandbits(1): cand ^= nv
            wt = (eval_pk(cand, cols_7) & notA_7).bit_count()
            if wt < w0: l0 = cand; w0 = wt
        # Greedy minimize L1 on A_7
        l1 = p1; w1 = (eval_pk(l1, cols_7) & A_7).bit_count()
        for nv in n1:
            w_try = (eval_pk(l1 ^ nv, cols_7) & A_7).bit_count()
            if w_try < w1: l1 ^= nv; w1 = w_try
        for _ in range(min(32, 1 << len(n1))):
            cand = p1
            for nv in n1:
                if rng.getrandbits(1): cand ^= nv
            wt = (eval_pk(cand, cols_7) & A_7).bit_count()
            if wt < w1: l1 = cand; w1 = wt
        tot7 = w0 + w1
        best.append((tot7, l0, a << 1, l0 ^ l1))
    best.sort()
    print(f"{label}: found {len(best)} solutions; best k=7 hits on fi==1: {[b[0] for b in best[:10]]}", flush=True)
    return best

pos_hi = np.flatnonzero(k_orig >= 8)
pos_7 = np.flatnonzero(k_orig == 7)
t0 = time.time()
best_pre = search_sparse_fi(X_pre, pos_hi, (k_orig == 8).astype(int), pos_7, trials=10000, label="FOLD_K PRE_FI (28 vars)", seed=42)
print(f"  search took {time.time()-t0:.2f}s", flush=True)

# Check if top sparse PRE_FI candidates make PRE_EIGHT rank-1 quadratic (saving 1.0 T!!)!
for tot7, l0, a, b in best_pre[:6]:
    fi_v = _mask_eval(X_pre, l0) ^ (_mask_eval(X_pre, a) & _mask_eval(X_pre, b))
    assert np.array_equal(fi_v[pos_hi], (k_orig[pos_hi] == 8).astype(int))
    idx1 = np.flatnonzero(fi_v == 1)
    idx0 = np.flatnonzero(fi_v == 0)
    r8 = find_rank1_fast(X_pre, idx1, k_orig == 8, trials=15000, seed=101)
    print(f"  FOLD_K fi (fi==1 has {len(idx1)} rows = 51 + {tot7} k7): rank1 PRE_EIGHT = {r8}", flush=True)
    if r8 is not None:
        r9 = find_rank1_fast(X_pre, idx0, k_orig == 9, trials=15000, seed=102)
        print(f"    -> rank1 PRE_NINE (fi==0 has {len(idx0)} rows) = {r9}", flush=True)
        if r9 is not None:
            print(f"  *** JACKPOT FOLD_K (-1.0 T: 9.0 -> 8.0 T)!! ***", flush=True)
            with open('architecture/neon58_norm/foldk_win.json', 'w') as f:
                json.dump({'PRE_FI': [l0, a, b], 'PRE_EIGHT_R1': list(r8), 'PRE_NINE_R1': list(r9), 'tot7': tot7}, f, indent=2)
            break

# Now test END.class POST_Q1 (30 vars): target == 1 on ALL 63 pos_hi rows, minimal weight on pos_7!
t0 = time.time()
best_post = search_sparse_fi(X_post, pos_hi, np.ones(255, dtype=int), pos_7, trials=10000, label="END POST_Q1 (30 vars)", seed=99)
print(f"  search took {time.time()-t0:.2f}s", flush=True)
for tot7, l0, a, b in best_post[:6]:
    q1_v = _mask_eval(X_post, l0) ^ (_mask_eval(X_post, a) & _mask_eval(X_post, b))
    assert np.all(q1_v[pos_hi] == 1)
    idx1 = np.flatnonzero(q1_v == 1)
    r_q2 = find_rank1_fast(X_post, idx1, k_orig >= 8, trials=15000, seed=201)
    print(f"  END Q1 (q1==1 has {len(idx1)} rows = 63 + {tot7} k7): rank1 POST_Q2 = {r_q2}", flush=True)
    if r_q2 is not None:
        print(f"  *** JACKPOT END.class (-1.5 T: 9.5 -> 8.0 T)!! ***", flush=True)
        with open('architecture/neon58_norm/end_win.json', 'w') as f:
            json.dump({'POST_Q1': [l0, a, b], 'POST_Q2_R1': list(r_q2), 'tot7': tot7}, f, indent=2)
        break
