"""Search for concrete Toffoli reductions in FOLD_K reverse (9.0 -> 7.0 or 8.0 T) and END.class (9.5 -> 7.0 or 8.0 T)!
All checks are exact over all 255 saturated inputs (x=1..255) using bitpacked GF(2) elimination."""
import sys, time, random
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import low_carries, _pack, PRE_FI, _fi_from_masks, projection, _mask_eval
from rare import cols
from prefix import compact, solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128

pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7) + low_carries(cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7))
post = cols(y, 25) + cols(v, 3) + cols(r, 2)

X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)    # 255 x 29
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)  # 255 x 31

def pack_cols(M, rows_idx):
    n = M.shape[1]
    return [_pack(M[rows_idx, j]) for j in range(n)]

def check_affine(M, rows_idx, tgt_bool):
    c_pk = pack_cols(M, rows_idx)
    t_pk = _pack(tgt_bool[rows_idx].astype(int))
    return solve(c_pk, t_pk)

def find_one_prod(M, rows_idx, tgt_bool, trials=15000, seed=1):
    """Find L0 ^ (A & B) == tgt_bool on rows_idx using fast bitpacked GF(2)."""
    n_tot = M.shape[1]  # includes constant col 0
    c_pk = pack_cols(M, rows_idx)
    one = c_pk[0]
    xx = c_pk[1:]
    n = len(xx)
    z = _pack(tgt_bool[rows_idx].astype(int))
    N_r = len(rows_idx)
    # First check if already affine!
    aff = solve(c_pk, z)
    if aff is not None:
        return (0, aff, 0, 0)
    rng = random.Random(seed)
    for tr in range(trials):
        w = rng.getrandbits(n)
        if not w: continue
        L = 0
        mm = w
        while mm:
            lsb = mm & -mm
            L ^= xx[lsb.bit_length() - 1]
            mm ^= lsb
        b0 = solve([one ^ L] + [vi & (one ^ L) for vi in xx], z & (one ^ L))
        if b0 is None: continue
        b1 = solve([L] + [vi & L for vi in xx], z & L)
        if b1 is None: continue
        return (tr + 1, b0, w << 1, b0 ^ b1)
    return None

def find_stump(M, rows_idx, tgt_bool, trials_w=4000, trials_q=2500, seed=1):
    """Find cubic stump L0 ^ (w & (v ^ (A & B))) == tgt_bool on rows_idx!
    w is an affine form such that tgt_bool is AFFINE on {w == 0}, and RANK-1 QUADRATIC on {w == 1}!"""
    c_pk = pack_cols(M, rows_idx)
    one = c_pk[0]
    xx = c_pk[1:]
    n = len(xx)
    z = _pack(tgt_bool[rows_idx].astype(int))
    rng = random.Random(seed)
    # Check random w (with const 0 or 1!) for affine on {w == 0}!
    hits = 0
    for tw in range(trials_w):
        wm = rng.getrandbits(n + 1)
        if (wm >> 1) == 0: continue
        W = 0
        mm = wm
        while mm:
            lsb = mm & -mm
            W ^= c_pk[lsb.bit_length() - 1]
            mm ^= lsb
        notW = one ^ W
        if notW == 0 or W == 0: continue
        # Check affine on {W == 0}!
        b0 = solve([notW] + [vi & notW for vi in xx], z & notW)
        if b0 is None:
            # Also try flipping W (check affine on {W == 1}!)
            b0 = solve([W] + [vi & W for vi in xx], z & W)
            if b0 is None:
                continue
            wm ^= 1
            W, notW = notW, W
        hits += 1
        # Now check if tgt ^ b0 is rank-1 quadratic on {W == 1}!
        # Evaluate b0 on rows_idx
        B0 = 0
        mm = b0
        while mm:
            lsb = mm & -mm
            B0 ^= c_pk[lsb.bit_length() - 1]
            mm ^= lsb
        rem_z = (z ^ B0) & W
        # Search for A such that rem_z is affine on {W==1 & A==0} and {W==1 & A==1}!
        for ta in range(trials_q):
            am = rng.getrandbits(n)
            if not am: continue
            A = 0
            mm = am
            while mm:
                lsb = mm & -mm
                A ^= xx[lsb.bit_length() - 1]
                mm ^= lsb
            W0 = W & (one ^ A)
            W1 = W & A
            c0 = solve([W0] + [vi & W0 for vi in xx], rem_z & W0)
            if c0 is None: continue
            c1 = solve([W1] + [vi & W1 for vi in xx], rem_z & W1)
            if c1 is None: continue
            return (tw + 1, hits, b0, wm, c0, am << 1, c0 ^ c1)
    return (None, hits)

# ==============================================================================
# TEST 1: FOLD_K reverse - Can we get 7.0 T or 8.0 T?
# ==============================================================================
print("=== TEST 1A: FOLD_K reverse - Direct cubic stump for [k>=8] on ALL 255 rows (28 vars) -> 7.0 T! ===", flush=True)
t0 = time.time()
res = find_stump(X_pre, np.arange(255), k_orig >= 8, trials_w=20000, trials_q=500, seed=101)
print(f"  Result ({time.time()-t0:.2f}s): {res}", flush=True)

print("\n=== TEST 1B: FOLD_K reverse - Better PRE_FI = A&B (k=9 -> 1, k=8 -> 0, k=9 affine on fi==1!) ===", flush=True)
# Note: in search_stumps_and_norm.py we found 4267 A's with <=16 k=8 hits!
# Let's check for ANY of those A's if there is B with 0 k=8 hits and k==9 AFFINE on {A&B == 1},
# AND check if [k==8] on {A&B == 0} has a cubic stump (making FOLD_K reverse = 8.0 T, saving 1.0 T!!)!
pos9 = np.flatnonzero(k_orig == 9)
pos8 = np.flatnonzero(k_orig == 8)
pos7 = np.flatnonzero(k_orig == 7)
# Fast row nullspace
def row_null_part(M_mat, rhs):
    R, C = M_mat.shape
    pivs = {}
    for r in range(R):
        vv = sum((1 << c) for c in range(C) if M_mat[r, c]) | (int(rhs[r]) << C)
        while vv & ((1 << C) - 1):
            p = (vv & ((1 << C) - 1)).bit_length() - 1
            if p not in pivs: pivs[p] = vv; break
            vv ^= pivs[p]
        else:
            if vv >> C: return None, []
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free_cols = [c for c in range(C) if c not in pivs]
    part = sum((1 << p) for p, vv in pivs.items() if (vv >> C) & 1)
    nulls = [(1 << fc) | sum((1 << p) for p, vv in pivs.items() if (vv >> fc) & 1) for fc in free_cols]
    return part, nulls

part9, nulls9 = row_null_part(X_pre[pos9], np.ones(len(pos9), dtype=int))
cols8 = [_pack(X_pre[pos8, c]) for c in range(29)]
cols7 = [_pack(X_pre[pos7, c]) for c in range(29)]
def eval_pk(vec, cols_pk):
    r = 0; mm = vec
    while mm:
        lsb = mm & -mm
        r ^= cols_pk[lsb.bit_length() - 1]
        mm ^= lsb
    return r

rng = random.Random(7)
best_fi = None
for _ in range(30000):
    a = part9
    for nv in nulls9:
        if rng.getrandbits(1): a ^= nv
    m8 = eval_pk(a, cols8)
    if m8.bit_count() > 14: continue
    idx8 = [pos8[i] for i in range(len(pos8)) if (m8 >> i) & 1]
    sub_r = np.concatenate([pos9, np.array(idx8, dtype=int)]) if idx8 else pos9
    sub_y = np.concatenate([np.ones(len(pos9), dtype=int), np.zeros(len(idx8), dtype=int)]) if idx8 else np.ones(len(pos9), dtype=int)
    pB, nB = row_null_part(X_pre[sub_r], sub_y)
    if pB is None: continue
    m7 = eval_pk(a, cols7)
    for _ in range(60):
        b = pB
        for nv in nB:
            if rng.getrandbits(1): b ^= nv
        hit7 = m7 & eval_pk(b, cols7)
        c7 = hit7.bit_count()
        if c7 <= 65:
            idx7 = [pos7[i] for i in range(len(pos7)) if (hit7 >> i) & 1]
            rows_fi1 = np.concatenate([pos9, np.array(idx7, dtype=int)]) if idx7 else pos9
            sol_L9 = check_affine(X_pre, rows_fi1, k_orig == 9)
            if sol_L9 is not None:
                best_fi = (c7, a, b, sol_L9)
                print(f"  *** FOUND fi=A&B with c7={c7}, L9 AFFINE! A={a}, B={b}, L9={sol_L9} ***", flush=True)
                break
    if best_fi: break

if best_fi:
    c7, a, b, sol_L9 = best_fi
    fi_val = _mask_eval(X_pre, a) & _mask_eval(X_pre, b)
    rows_fi0 = np.flatnonzero(fi_val == 0)
    print(f"  Checking cubic stump for k==8 on fi==0 ({len(rows_fi0)} rows, 28 vars)...", flush=True)
    t0 = time.time()
    st8 = find_stump(X_pre, rows_fi0, k_orig == 8, trials_w=15000, trials_q=3000, seed=202)
    print(f"  Stump k==8 on fi==0 ({time.time()-t0:.2f}s): {st8}", flush=True)
    # Also check with 26 vars (pre[:26]) in case we retire low[1], low[2] before stump!
    st8_26 = find_stump(X_pre[:, :27], rows_fi0, k_orig == 8, trials_w=15000, trials_q=3000, seed=203)
    print(f"  Stump k==8 on fi==0 (26 vars): {st8_26}", flush=True)

# ==============================================================================
# TEST 2: END.class - Direct cubic stump for [k>=8] on ALL 255 rows of post (30 vars) -> saves 2.5 T!
# AND check better POST_Q1 so POST_Q2 becomes RANK-1 quadratic (saves 1.5 T!)!
# ==============================================================================
print("\n=== TEST 2A: END.class - Direct cubic stump for [k>=8] on ALL 255 rows (30 vars) -> -2.5 T! ===", flush=True)
t0 = time.time()
res_e = find_stump(X_post, np.arange(255), k_orig >= 8, trials_w=20000, trials_q=500, seed=303)
print(f"  Result ({time.time()-t0:.2f}s): {res_e}", flush=True)

print("\n=== TEST 2B: END.class - Better POST_Q1 (fewer k=7 rows -> POST_Q2 rank-1 -> -1.5 T!) ===", flush=True)
# Note: POST_Q1 needs to be 1 on all 63 k>=8 rows, and 0 on as many k=7 rows as possible!
# Wait: 63 rows > 31 cols, so L0 ^ (A & B) with L0=1 (i.e. 1 ^ (A&B) = ~(A&B)!) only needs A&B == 0 on all 63 k>=8 rows,
# meaning A==0 OR B==0 on every k>=8 row!
# How to find A, B with A&B == 0 on all 63 k>=8 rows and A&B == 1 on LOTS of k=7 rows?
# Pick random A, let S = {k>=8 and A==1} (about 31 rows -> ONLY 31 rows!), solve for B == 0 on S!
# Wait: 31 cols vs ~25 rows -> GUARANTEED TO HAVE SOLUTIONS FOR B!!
# And on k=7 rows where A==1 (~96 rows), B==1 on ~48 rows -> kills ~48 k=7 rows!
# Wait: if A has ONLY ~18-24 ones on k>=8, B has dim ~7-13, so we can pick B to kill ~70-85 k=7 rows,
# leaving ONLY ~110-120 rows total in {POST_Q1 == 1}!!
# Check if POST_Q2 becomes RANK-1 QUADRATIC on {POST_Q1 == 1}!!
cols_p_hi = [_pack(X_post[k_orig >= 8, c]) for c in range(31)]
cols_p_7 = [_pack(X_post[pos7, c]) for c in range(31)]
pos_hi = np.flatnonzero(k_orig >= 8)
best_q1 = []
for _ in range(30000):
    a = rng.getrandbits(31)
    if (a >> 1) == 0: continue
    mhi = eval_pk(a, cols_p_hi)
    whi = mhi.bit_count()
    if whi > 28 or whi < 8: continue
    idx_hi = [pos_hi[i] for i in range(len(pos_hi)) if (mhi >> i) & 1]
    pB, nB = row_null_part(X_post[idx_hi], np.zeros(len(idx_hi), dtype=int))
    if not nB: continue
    m7 = eval_pk(a, cols_p_7)
    for _ in range(15):
        b = 0
        for nv in nB:
            if rng.getrandbits(1): b ^= nv
        if (b >> 1) == 0: continue
        killed = (m7 & eval_pk(b, cols_p_7)).bit_count()
        if killed >= 85:
            best_q1.append((killed, a, b))
best_q1.sort(reverse=True)
print(f"  Found {len(best_q1)} POST_Q1=1^(A&B) killing >=85 of 192 k=7 rows (best killed={best_q1[0][0] if best_q1 else None} -> only {255-(best_q1[0][0] if best_q1 else 0)} rows left!)", flush=True)
for killed, a, b in best_q1[:8]:
    q1_v = 1 ^ (_mask_eval(X_post, a) & _mask_eval(X_post, b))
    r_idx = np.flatnonzero(q1_v == 1)
    res_q2 = find_one_prod(X_post, r_idx, k_orig >= 8, trials=10000, seed=404)
    print(f"    killed={killed} (rows={len(r_idx)}): rank-1 Q2 = {res_q2}", flush=True)
    if res_q2 is not None:
        print(f"    *** JACKPOT END.class (-1.5 T)!! Q1=(1,{a},{b}), Q2={res_q2} ***", flush=True)
        break
