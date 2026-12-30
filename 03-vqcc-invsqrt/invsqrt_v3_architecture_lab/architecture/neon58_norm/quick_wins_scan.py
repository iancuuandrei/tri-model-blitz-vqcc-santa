"""10-second concrete win scanner for:
1. FOLD_K reverse: better PRE_FI (28 vars) -> rank-1 PRE_EIGHT (-1.0 T: 9.0 -> 8.0 T)!
2. END.class: better POST_Q1 (30 vars) -> rank-1 POST_Q2 (-1.5 T: 9.5 -> 8.0 T)!
3. NORM: check SMALL_N with n1^n2==n3 (and check exact phase accuracy!).
4. NORM: check Reverse NORM m6/m5/m4/m2 exact algebraic optimization!
"""
import sys, time, random, json
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import low_carries, _pack, _mask_eval, PRE_FI, _fi_from_masks, projection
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

def find_rank1_fast(M, rows_idx, tgt_bool, trials=15000, seed=1):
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

def search_best_split(M, pos_hi, tgt_hi, pos_7, trials=30000, seed=42, want_side1_small=True):
    """Find L0 ^ (A & B) == tgt_hi on pos_hi (63 rows) with MINIMAL weight on pos_7 (192 rows)!
    NO artificial c0<=C+1 filter — solve directly with bitpacked solve()!"""
    C = M.shape[1]
    n = C - 1
    c_hi = [_pack(M[pos_hi, j]) for j in range(C)]
    c_7 = [_pack(M[pos_7, j]) for j in range(C)]
    one_hi = c_hi[0]; xx_hi = c_hi[1:]
    one_7 = c_7[0]; xx_7 = c_7[1:]
    z_hi = _pack(tgt_hi[pos_hi].astype(int))
    rng = random.Random(seed)
    best = []
    for tr in range(trials):
        w = rng.getrandbits(n)
        if not w: continue
        L_hi = eval_pk(w, xx_hi)
        b0 = solve([one_hi ^ L_hi] + [vi & (one_hi ^ L_hi) for vi in xx_hi], z_hi & (one_hi ^ L_hi))
        if b0 is None: continue
        b1 = solve([L_hi] + [vi & L_hi for vi in xx_hi], z_hi & L_hi)
        if b1 is None: continue
        # Evaluate on pos_7!
        L_7 = eval_pk(w, xx_7)
        v0_7 = eval_pk(b0, c_7)
        v1_7 = eval_pk(b1, c_7)
        fi_7 = (v0_7 & (one_7 ^ L_7)) | (v1_7 & L_7)
        w7 = fi_7.bit_count()
        score = w7 if want_side1_small else (192 - w7)
        if len(best) < 12 or score < best[-1][0]:
            best.append((score, w7, b0, w << 1, b0 ^ b1))
            best.sort()
            best = best[:12]
    return best

pos_hi = np.flatnonzero(k_orig >= 8)
pos_7 = np.flatnonzero(k_orig == 7)

print("=== 1. FOLD_K PRE_FI (28 vars) minimizing k=7 hits on fi==1 (k=8 side) ===", flush=True)
t0 = time.time()
b_pre = search_best_split(X_pre, pos_hi, (k_orig == 8).astype(int), pos_7, trials=40000, seed=42, want_side1_small=True)
print(f"  Done in {time.time()-t0:.2f}s, top k7 on fi==1: {[b[1] for b in b_pre]}", flush=True)
for score, w7, l0, a, b in b_pre[:5]:
    fi_v = _mask_eval(X_pre, l0) ^ (_mask_eval(X_pre, a) & _mask_eval(X_pre, b))
    idx1 = np.flatnonzero(fi_v == 1)
    idx0 = np.flatnonzero(fi_v == 0)
    r8 = find_rank1_fast(X_pre, idx1, k_orig == 8, trials=25000, seed=11)
    print(f"  w7={w7} (fi==1 rows={len(idx1)}): rank1 PRE_EIGHT = {r8}", flush=True)
    if r8 is not None:
        r9 = find_rank1_fast(X_pre, idx0, k_orig == 9, trials=25000, seed=12)
        print(f"    -> rank1 PRE_NINE (fi==0 rows={len(idx0)}) = {r9}", flush=True)
        if r9 is not None:
            print("  *** JACKPOT FOLD_K REVERSE (-1.0 T: 9.0 -> 8.0 T)!! ***", flush=True)
            with open('architecture/neon58_norm/foldk_win.json', 'w') as f:
                json.dump({'PRE_FI': [l0, a, b], 'PRE_EIGHT_R1': list(r8), 'PRE_NINE_R1': list(r9), 'w7': w7}, f, indent=2)
            break

print("\n=== 2. FOLD_K PRE_FI (28 vars) minimizing k=7 hits on fi==0 (k=9 side -> affine L9?!) ===", flush=True)
t0 = time.time()
b_pre0 = search_best_split(X_pre, pos_hi, (k_orig == 8).astype(int), pos_7, trials=40000, seed=43, want_side1_small=False)
print(f"  Done in {time.time()-t0:.2f}s, top k7 on fi==0: {[192-b[1] for b in b_pre0]}", flush=True)

print("\n=== 3. END POST_Q1 (30 vars) minimizing k=7 hits on q1==1 ===", flush=True)
t0 = time.time()
b_post = search_best_split(X_post, pos_hi, np.ones(255, dtype=int), pos_7, trials=40000, seed=99, want_side1_small=True)
print(f"  Done in {time.time()-t0:.2f}s, top k7 on q1==1: {[b[1] for b in b_post]}", flush=True)
for score, w7, l0, a, b in b_post[:5]:
    q1_v = _mask_eval(X_post, l0) ^ (_mask_eval(X_post, a) & _mask_eval(X_post, b))
    idx1 = np.flatnonzero(q1_v == 1)
    rq2 = find_rank1_fast(X_post, idx1, k_orig >= 8, trials=25000, seed=21)
    print(f"  w7={w7} (q1==1 rows={len(idx1)}): rank1 POST_Q2 = {rq2}", flush=True)
    if rq2 is not None:
        print("  *** JACKPOT END.class (-1.5 T: 9.5 -> 8.0 T)!! ***", flush=True)
        with open('architecture/neon58_norm/end_win.json', 'w') as f:
            json.dump({'POST_Q1': [l0, a, b], 'POST_Q2_R1': list(rq2), 'w7': w7}, f, indent=2)
        break
