"""TEST FOLD_K COMPRESSION (-1.00 to -2.00 T, 100% bit-exact, zero margin change!)
1. On existing PRE_FI (126 pts in Half 0, 129 pts in Half 1):
   - Can Half 0 drop from 3 T -> 2 T (pure 1-AND h = w2_0 & v0, i.e., w2_0 has <=26 pts containing all 12 of k==9)?
   - Can Half 1 drop from 4 T -> 3 T (zero leaf or constant-1 leaf on w2_1)?
2. Search better 1-product PRE_FI = L0 ^ (A & B) where Half 0 drops to 2 T (or 1 T!) AND Half 1 fits in <= 4 T (or 3 T!)!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from scale import cols, PRE_FI, _mask_eval, _solve_affine, _pack, _fi_from_masks, projection
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
y9 = (k_orig == 9).astype(np.int64)  # 12 ones (x=4..15)
y8 = (k_orig == 8).astype(np.int64)  # 51 ones (x=1,2,3,16..63)
y7 = (k_orig == 7).astype(np.int64)  # 192 ones

# Compute basis of the nullspace of X[y9 == 1] (hyperplanes == 0 on all 12 pts of k==9!)
# Wait: we want hyperplanes == 1 on all 12 pts of k==9 (just flip bit 0 = constant 1!)
# So find nullspace of X[y9 == 1] over GF(2) (dim = 26 - rank(X[y9==1]) >= 14 -> 16,384 hyperplanes!)
def gf2_nullspace(M):
    """Return basis rows (as int bitmasks of len n_cols) of {w : M @ w = 0 mod 2}."""
    m, n = M.shape
    A = [sum(int(M[i, j]) << j for j in range(n)) for i in range(m)]
    piv = {}
    for row in A:
        while row:
            b = row.bit_length() - 1
            if b not in piv:
                piv[b] = row; break
            row ^= piv[b]
    # Back-substitute pivots so each pivot col only appears in its own row
    piv_cols = sorted(piv.keys())
    for i, c in enumerate(piv_cols):
        for c2 in piv_cols[i+1:]:
            if (piv[c2] >> c) & 1:
                piv[c2] ^= piv[c]
    free_cols = [c for c in range(n) if c not in piv]
    basis = []
    for fc in free_cols:
        w = 1 << fc
        for pc, row in piv.items():
            if (row >> fc) & 1:
                w |= 1 << pc
        basis.append(w)
    return basis

# Test 1: Check ALL hyperplanes == 1 on k==9!
# Note: w is 1 on all 12 pts of y9 iff (w ^ 1) is 0 on all 12 pts of y9!
ns9 = gf2_nullspace(X[y9 == 1])
print(f"Nullspace dim of k==9 (12 pts in 26 cols): {len(ns9)} ({1<<len(ns9)} hyperplanes == 1 on k==9!)")

# Precompute evaluation of every basis vector on all 255 points (as 255-bit ints!)
ev9 = [_pack(_mask_eval(X, w)) for w in ns9]
all1 = (1 << 255) - 1
m9 = _pack(y9); m8 = _pack(y8); m7 = _pack(y7)

# Check existing PRE_FI Half 0!
fi0 = _fi_from_masks(25, PRE_FI)
hi0 = projection(pre, fi0)
mh0 = _pack(1 - hi0)  # 126 pts in Half 0
mh1 = _pack(hi0)      # 129 pts in Half 1
print(f"Existing PRE_FI: Half0={mh0.bit_count()} pts (k9={(mh0&m9).bit_count()}), Half1={mh1.bit_count()} pts (k8={(mh1&m8).bit_count()})")

# Exhaustively scan ALL 2^len(ns9) hyperplanes == 1 on k==9!
# Check min surviving pts in Half 0 (and check if pure affine works on those surviving pts -> Half 0 = 2.00 T!!)
t0 = time.time()
best_h0 = (999, 0)
solved_h0_2T = None
# Enumerate via Gray code in 0.1s!
cur_ev = all1  # corresponds to w = 1 (constant 1)
cur_w = 1
for idx in range(1, 1 << len(ns9)):
    lsb = (idx & -idx).bit_length() - 1
    cur_ev ^= ev9[lsb]
    cur_w ^= ns9[lsb]
    surv = cur_ev & mh0
    cnt = surv.bit_count()
    if cnt < best_h0[0]:
        best_h0 = (cnt, cur_w)
    if cnt <= 30:
        # Test if affine leaf separates y9 from rest of surv!
        sel = np.array([(surv >> i) & 1 for i in range(255)], dtype=bool)
        cols_pk = [_pack(X[sel, j]) for j in range(26)]
        ans = solve(cols_pk, _pack(y9[sel]))
        if ans is not None:
            solved_h0_2T = (cur_w, ans, cnt)
            break

print(f"Existing PRE_FI Half 0 scan ({time.time()-t0:.2f}s): min surv={best_h0[0]} pts | 2-T SOLVED: {solved_h0_2T is not None}", flush=True)
if solved_h0_2T:
    print(f"  *** JACKPOT! EXISTING PRE_FI HALF 0 DROPS 3 T -> 2 T (-1.00 T IMMEDIATELY!!) ***")
    print(f"  w2_0={solved_h0_2T[0]}, v0={solved_h0_2T[1]}, surv_pts={solved_h0_2T[2]}")

# Test 2: Can ANY hyperplane == 1 on k==9 have ONLY <= 12 pts of k==8 (so A & B separates k9 from k8 with TINY Half 0)?!
print("\n=== Scanning ALL 2^14 hyperplanes == 1 on k==9 for small k8 + small k7 (for 1-T / 2-T Half 0)! ===")
best_k8 = []
cur_ev = all1; cur_w = 1
for idx in range(1, 1 << len(ns9)):
    lsb = (idx & -idx).bit_length() - 1
    cur_ev ^= ev9[lsb]; cur_w ^= ns9[lsb]
    c8 = (cur_ev & m8).bit_count()
    c7 = (cur_ev & m7).bit_count()
    if c8 <= 14:
        best_k8.append((c8, c7, cur_w, cur_ev))
best_k8.sort()
print(f"Found {len(best_k8)} hyperplanes == 1 on k==9 with <= 14 pts of k==8! Top 5:")
for c8, c7, w, ev in best_k8[:5]:
    print(f"  c8={c8:2d}, c7={c7:3d}, w={w}")

# Also check Half 1 of existing PRE_FI: can Half 1 drop from 4 T -> 3 T (a zero leaf or constant-1 leaf on w2_1)?!
# A zero leaf on Half 1 needs a hyperplane == 1 on ALL 51 pts of k==8 (inside Half 1)!
ns8 = gf2_nullspace(X[y8 == 1])
print(f"\nNullspace dim of k==8 (51 pts in 26 cols): {len(ns8)}")
# A constant-1 leaf on Half 1 needs a hyperplane == 0 on all 78 pts of k==7 in Half 1!
sel_h1_k7 = (hi0 == 1) & (y7 == 1)
ns_h1_k7 = gf2_nullspace(X[sel_h1_k7])
print(f"Nullspace dim of (Half 1 & k==7) ({int(sel_h1_k7.sum())} pts in 26 cols): {len(ns_h1_k7)}")
# What about ONE affine leaf (not zero leaf, just 1 affine leaf on w2_1==0 and 1-AND leaf on w2_1==1 -> 3.00 T!!)?
# Wait: Half 1 has 129 pts (51 of k8, 78 of k7). If w2_1 splits 129 into <= 30 pts (affine!) + ~100 pts (1-AND? No, 100 pts needs 4 leaves!).
# Wait: check if ANY random/structured w2_1 makes Half 1 have 1 affine leaf + 1 1-AND leaf (= 3 T instead of 4 T!)!
# Let's test if existing w2_1 or a random search finds 3-T Half 1!
print("Done!")
