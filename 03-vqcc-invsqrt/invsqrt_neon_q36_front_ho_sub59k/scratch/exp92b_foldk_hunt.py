"""HUNT FOR -1.00 TO -2.00 T IN FOLD_K (100% BIT-EXACT, ZERO MARGIN CHANGE)!
Searches 1-product witnesses fi = L0 ^ (A & B) separating k==9 (12 pts) from k==8 (51 pts) such that:
  - Case A (-2.00 T!!): Half 0 is PURE AFFINE (1 T!) AND Half 1 fits in 4 T -> total 7 T (vs 9 T)!
  - Case B (-1.00 T!!): Half 0 is 1-AND (2 T!) AND Half 1 fits in 4 T -> total 8 T (vs 9 T)!
  - Case C (-1.00 T!!): Half 0 is PURE AFFINE (1 T!) AND Half 1 fits in 5 T (e.g. 5-leaf or rank-4) -> total 8 T (vs 9 T)!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from scale import cols, _mask_eval, _pack, PRE_FI, _fi_from_masks, projection, PRE_SPLIT_TREE
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
y9 = (k_orig == 9).astype(np.int64)  # 12 pts
y8 = (k_orig == 8).astype(np.int64)  # 51 pts
y7 = (k_orig == 7).astype(np.int64)  # 192 pts

# First inspect HOW [Neon #4]'s PRE_SPLIT_TREE works on Half 1 (129 pts)!
fi0 = _fi_from_masks(25, PRE_FI)
hi0 = projection(pre, fi0)
(w2_0, w3_01), (w2_1, w3_10, w3_11) = PRE_SPLIT_TREE
Xh1 = X[hi0 == 1]; yh1 = y8[hi0 == 1]
l2_1 = _mask_eval(Xh1, w2_1)
for qv, w3 in [(0, w3_10), (1, w3_11)]:
    qm = l2_1 == qv
    Xq, yq = Xh1[qm], yh1[qm]
    l3 = _mask_eval(Xq, w3)
    print(f"Baseline Half 1 q={qv}: total={len(yq)} -> l3=0: {int((l3==0).sum())} pts ({int(yq[l3==0].sum())} pos), l3=1: {int((l3==1).sum())} pts ({int(yq[l3==1].sum())} pos)")

def gf2_nullspace(M):
    m, n = M.shape
    A = [sum(int(M[i, j]) << j for j in range(n)) for i in range(m)]
    piv = {}
    for row in A:
        while row:
            b = row.bit_length() - 1
            if b not in piv: piv[b] = row; break
            row ^= piv[b]
    piv_cols = sorted(piv.keys())
    for i, c in enumerate(piv_cols):
        for c2 in piv_cols[i+1:]:
            if (piv[c2] >> c) & 1: piv[c2] ^= piv[c]
    free_cols = [c for c in range(n) if c not in piv]
    basis = []
    for fc in free_cols:
        w = 1 << fc
        for pc, row in piv.items():
            if (row >> fc) & 1: w |= 1 << pc
        basis.append(w)
    return basis

# Fast check if a subset (X_sub, y_sub) is affine-separable (solve_affine != None)
def is_affine(Xs, ys):
    if len(ys) == 0 or not np.any(ys) or np.all(ys): return True
    cols_pk = [_pack(Xs[:, j]) for j in range(26)]
    return solve(cols_pk, _pack(ys)) is not None

# Fast check if (Xq, yq) admits a 1-AND split w3 (l3==0 affine AND l3==1 affine)!
# KEY TRICK: For yq to be a 1-AND function v0 ^ (w3 & dv):
# Wait: for ANY candidate linear function v0, the error e = yq ^ (Xq @ v0) must vanish on w3==0,
# AND e must be affine on w3==1! Better: pick w3 by random/structured search or check how many pts!
# Wait: if len(yq) <= 52, any random w3 splits it into ~26 + ~26, where affine succeeds iff rank <= 26!
# Even smarter: for a given (Xq, yq) of size M <= 56, we want w3 such that BOTH sides are affine.
# Check if Xq has a linear dependence among its rows: if M <= 52, random w3 succeeds with ~50% probability if M <= 48!
rng = np.random.default_rng(42)

def find_1and_split(Xq, yq, tries=400):
    M = len(yq)
    if is_affine(Xq, yq): return 0  # 0 ANDs!!
    if M > 60: return None
    # Fast vectorized random hyperplanes + bias toward balanced splits (<= 26 each side!)
    # Prepack Xq columns
    cols_arr = Xq  # M x 26
    for _ in range(tries):
        w = int(rng.integers(1, 1 << 26))
        l3 = _mask_eval(cols_arr, w)
        n0 = int((l3 == 0).sum()); n1 = M - n0
        if n0 > 28 or n1 > 28: continue
        if is_affine(cols_arr[l3 == 0], yq[l3 == 0]) and is_affine(cols_arr[l3 == 1], yq[l3 == 1]):
            return w
    return None

def find_half1_4T(Xh1, yh1, w2_tries=200, w3_tries=300):
    """Find (w2_1, w3_10, w3_11) for Half 1 (4 T), OR even 3 T if one quarter is affine!"""
    M = len(yh1)
    # Wait: if M > 118, can 4 affine leaves cover M points?
    # Look at Baseline Half 1 above to see exact leaf sizes!
    for _ in range(w2_tries):
        w2 = int(rng.integers(1, 1 << 26))
        l2 = _mask_eval(Xh1, w2)
        n0 = int((l2 == 0).sum()); n1 = M - n0
        if n0 > 58 or n1 > 58: continue
        w3_0 = find_1and_split(Xh1[l2 == 0], yh1[l2 == 0], tries=w3_tries)
        if w3_0 is None: continue
        w3_1 = find_1and_split(Xh1[l2 == 1], yh1[l2 == 1], tries=w3_tries)
        if w3_1 is not None:
            cost = 2 + (0 if w3_0 == 0 else 1) + (0 if w3_1 == 0 else 1)
            return cost, (w2, w3_0, w3_1)
    return None

# Step 1: Test if ANY (w2_1, w3_10, w3_11) works on existing Half 1 (129 pts) at 3 T (one quarter affine!)
# Wait: let's first see what baseline Half 1 printed!
print("\n=== Step 1: Generating PRE_FI = L0 ^ (A & B) candidates with Half 0 <= 115 pts and checking 2-T Half 0 + 4-T Half 1! ===", flush=True)
# Note: To get Half 0 of size ~100..115 (so Half 1 is ~140..155) OR Half 0 of size ~140 (so Half 1 is ~115!!):
# WAIT A SECOND!! STOP!!
# IF Half 0 IS ~145 PTS AND Half 1 IS ~110 PTS (ONLY 110 PTS IN Half 1!!):
#   - Can Half 0 (145 pts, ONLY 12 of k==9!) STILL have a 2-T split? Check!
#   - Can Half 1 (110 pts, 51 of k==8) fit in 3 T (1 affine quarter + 1 1-AND quarter -> 26 + 52 = 78 < 110? No, 110 pts needs 4 leaves -> 4 T!)
#   - WHAT ABOUT Half 1 <= 104 PTS (4 * 26 = 104 -> 4 T GUARANTEED!!)?
#     Wait: if Half 1 has ~104 pts, Half 0 has ~151 pts.
#   - WHAT ABOUT Half 0 = 25 PTS (PURE AFFINE = 1 T!) -> Half 1 has 230 pts! Can Half 1 fit in 5 T?!
#     Wait: 5 T in Half 1 = 3 quarters? No, 1 extra AND gives 5 leaves (5 * 26 = 130 < 230) or 6 leaves (6 * 26 = 156 < 230).
#     Wait: how did Baseline Half 1 fit 129 pts in 4 leaves?! Look at the print above!

ns9 = gf2_nullspace(X[y9 == 1])
ev9 = [_pack(_mask_eval(X, w)) for w in ns9]
all1 = (1 << 255) - 1
m9 = _pack(y9); m8 = _pack(y8); m7 = _pack(y7)

# Collect hyperplanes == 1 on k==9 with c8 <= 14
good_A = []
cur_ev = all1; cur_w = 1
for idx in range(1, 1 << len(ns9)):
    lsb = (idx & -idx).bit_length() - 1
    cur_ev ^= ev9[lsb]; cur_w ^= ns9[lsb]
    c8 = (cur_ev & m8).bit_count()
    if c8 <= 12:
        good_A.append((c8, (cur_ev & m7).bit_count(), cur_w, cur_ev))
good_A.sort()
print(f"Found {len(good_A)} hyperplanes A (==1 on k9) with <=12 pts of k8!", flush=True)

# For each A, find B == 1 on k9 and == 0 on (A & k8) -> then (A & B) == 1 on ALL k9 and 0 on ALL k8!
# Wait: then L0 = 0 gives hi = A & B (0 on k8 -> wait, we want hi=0 on k9, hi=1 on k8, so L0 = 1 -> hi = 1 ^ (A & B)!)
# Even MORE general: pick ANY L0 such that on (k8 | k9), L0 is 1 on k8 except where A&B flips it!
# Wait: let's FIRST check L0 = 1 (hi = 1 ^ (A & B), so Half 0 = (A & B == 1)!) -> Half 0 size = 12 + c7_AB!
best_ab = []
for c8, c7, wA, evA in good_A[:40]:
    sel_A = np.array([(evA >> i) & 1 for i in range(255)], dtype=bool)
    # Constraints on B: B == 1 on y9, B == 0 on (sel_A & y8)
    sel_con = (y9 == 1) | (sel_A & (y8 == 1))
    Xc = X[sel_con]
    yc = y9[sel_con]
    # Solve particular B0 and nullspace of Xc!
    cols_pk = [_pack(Xc[:, j]) for j in range(26)]
    B0 = solve(cols_pk, _pack(yc))
    if B0 is None: continue
    nsB = gf2_nullspace(Xc)
    evB0 = _pack(_mask_eval(X, B0))
    ev_nsB = [_pack(_mask_eval(X, w)) for w in nsB]
    # Enumerate all 2^len(nsB) valid B!
    cur_e = evB0; cur_b = B0
    for j in range(1 << len(nsB)):
        if j > 0:
            lsb = (j & -j).bit_length() - 1
            cur_e ^= ev_nsB[lsb]; cur_b ^= nsB[lsb]
        h0_mask = evA & cur_e
        assert (h0_mask & m9) == m9 and (h0_mask & m8) == 0
        sz0 = h0_mask.bit_count()
        best_ab.append((sz0, wA, cur_b, h0_mask))

best_ab.sort()
print(f"Generated {len(best_ab)} exact (A, B) pairs for hi = 1 ^ (A & B)! Half 0 size range: [{best_ab[0][0]}, {best_ab[-1][0]}]", flush=True)
# Check smallest Half 0 for PURE AFFINE (1 T Half 0!!)!
for sz0, wA, wB, h0m in best_ab[:20]:
    sel0 = np.array([(h0m >> i) & 1 for i in range(255)], dtype=bool)
    if is_affine(X[sel0], y9[sel0]):
        print(f"  *** 1-T PURE AFFINE Half 0 FOUND! sz0={sz0} (Half 1 sz={255-sz0}), wA={wA}, wB={wB} ***", flush=True)
        break

# Now ALSO check L0 != 1! Specifically, for ANY balanced Half 0 (~100..135 pts), check if 2-T Half 0 (w2_0 & v0) exists!
# Wait: with L0 = (random/chosen linear fn), hi = L0 ^ (A & B) puts ~100 pts in Half 0 and ~155 pts in Half 1!
# Wait: for Half 0 to be 2-T (1 AND: w2_0 & v0), we ONLY need SOME w2_0 in ns9 such that (Half 0 & w2_0) is affine!
# Let's check for the LARGEST Half 0 in best_ab (so Half 1 is SMALLEST!) AND check general L0!
print(f"Largest Half 0 from L0=1: sz0={best_ab[-1][0]} (Half 1 sz={255-best_ab[-1][0]})", flush=True)
