"""TEST HUGE BREAKTHROUGH IN REVERSE FOLD_K (scale.py):
1. Check current PRE_FI / PRE_NINE / PRE_EIGHT row counts on x=1..255!
2. Search for PRE_FI (rank-1 on 26 bits joint+c2, or 27 bits joint+c2+c3!) that makes:
   - PRE_NINE AFFINE on 28 bits (joint+c2+c3+c4) -> SAVES -1.00 T (-36.0 pts)!!
   - AND/OR PRE_EIGHT RANK-1 on 27 bits (joint+c2+c3, only retiring c4!) -> SAVES -1.00 T (-36.0 pts)!!
   - OR BOTH -> SAVES -2.00 T (-72.0 pts)!!
3. Also check if PRE_EIGHT on 27 bits (joint+c2+c3) is ALREADY rank-1 with a better PRE_FI!
"""
import sys, time
import numpy as np
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')

from exception import adjust_pre_div2
from folded import correction
from scale import low_carries, PRE_FI, PRE_NINE, PRE_EIGHT, _mask_eval
from rare import cols

t0 = time.time()
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre25 = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
lc = low_carries(pre25)  # [c2, c3, c4]
pre28 = pre25 + lc       # 28 bits!
X28 = np.column_stack([np.ones(255, dtype=np.int64)] + pre28)  # 255 x 29 (col 0 = const 1)
X27 = X28[:, :28]  # 1 + 25 + c2 + c3
X26 = X28[:, :27]  # 1 + 25 + c2

is7 = (k_orig == 7)  # 192 rows (x=64..255)
is8 = (k_orig == 8)  # 51 rows (x=1..3, 16..63)
is9 = (k_orig == 9)  # 12 rows (x=4..15)
print(f"Row counts: k=7: {is7.sum()}, k=8: {is8.sum()}, k=9: {is9.sum()}")

# Check current PRE_FI
L0, A, B = PRE_FI
fi_cur = _mask_eval(X26, L0) ^ (_mask_eval(X26, A) & _mask_eval(X26, B))
print(f"Current PRE_FI: split==0 has k=9:{(is9 & (fi_cur==0)).sum()}, k=8:{(is8 & (fi_cur==0)).sum()}, k=7:{(is7 & (fi_cur==0)).sum()}")
print(f"Current PRE_FI: split==1 has k=9:{(is9 & (fi_cur==1)).sum()}, k=8:{(is8 & (fi_cur==1)).sum()}, k=7:{(is7 & (fi_cur==1)).sum()}")

# GF(2) helper: check if target y is affine in X_mat (columns = bits)!
def pack_col(col):
    return int.from_bytes(np.packbits(col.astype(np.uint8), bitorder='little'), 'little')

def solve_affine_gf2(X_mat, y):
    m = X_mat.shape[1]
    bas = {}
    for j in range(m):
        w = pack_col(X_mat[:, j])
        mm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b
    sol = 0; z = pack_col(y)
    while z:
        p = z.bit_length() - 1
        if p not in bas: return None
        a, b = bas[p]; sol ^= b; z ^= a
    return sol

def gf2_rank_nulls(X_mat, y):
    """Return (particular_sol_mask, list_of_null_masks) for X_mat @ w == y over GF(2), or (None, [])."""
    m = X_mat.shape[1]
    bas = {}
    nulls = []
    for j in range(m):
        w = pack_col(X_mat[:, j])
        mm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b
        else:
            nulls.append(mm)
    sol = 0; z = pack_col(y)
    while z:
        p = z.bit_length() - 1
        if p not in bas: return None, []
        a, b = bas[p]; sol ^= b; z ^= a
    return sol, nulls

# Wait: FIRST check if PRE_NINE is ALREADY affine on 28 bits for current PRE_FI? (Probably not: 12+106=118 rows)
m0 = (fi_cur == 0)
print("Current PRE_NINE affine on 28b?", solve_affine_gf2(X28[m0], is9[m0]) is not None)

# NOW THE GENIUS CONSTRUCTION FOR MAKING PRE_NINE AFFINE (-1.0 T)!!
# Wait: PRE_FI = L0 ^ (A & B) MUST satisfy:
#   - on k=9 (12 rows): fi = 0
#   - on k=8 (51 rows): fi = 1
#   - on k=7 (192 rows): fi is FREE!
# Suppose we WANT PRE_NINE (target: 1 on k=9, 0 on k=7 & (fi==0)) to be AFFINE: L_nine(X28)!!
# Wait: an affine function L_nine(X28) is 1 on all 12 k=9 rows -> there is a 29 - 12 = 17-dim affine space of L_nine!
# For ANY chosen L_nine (equal to 1 on all 12 k=9 rows!), WHICH k=7 rows are FORBIDDEN from having fi == 0?!
# ONLY the k=7 rows where L_nine == 1 (about HALF of k=7, ~96 rows!)!!
# Wait: ALL k=7 rows where L_nine == 0 are ALLOWED to have fi == 0 (because L_nine ALREADY says 0 on them!)!!
# WAIT A SECOND!! STOP EVERYTHING!! READ THAT AGAIN!!
# If L_nine(x) == 1 on k=9, then we ONLY need:
#   - fi(x) == 0 on k=9 (12 rows)
#   - fi(x) == 1 on k=8 (51 rows) AND on (k=7 & L_nine == 1) (~96 rows? No, we can pick L_nine with MINIMUM weight on k=7!!)!
#   Wait: 12 + 51 + min_weight(L_nine on k=7)!
#   Can L_nine have weight ~60 on k=7, and can rank-1 fi = L0 ^ (A & B) satisfy:
#     fi = 0 on k=9 (12 rows)
#     fi = 1 on k=8 (51 rows) U {k=7 : L_nine == 1}?!
#   HOW TO TEST THAT DIRECTLY?!
#   Pick A, B (Wait: fi = 0 on k=9 and fi = 1 on k=8 means:
#     Method 1: L0 = 1 on k=8, 0 on k=9? No, L0 ^ (A & B) = 0 on k=9, 1 on k=8!
#     Specifically, if fi = L0 ^ (A & B), pick L_nine first (such that L_nine = 1 on k=9, minimizing #{k=7 : L_nine=1}),
#     OR EVEN BETTER: pick (A, B) of PRE_FI FIRST (with A = 0 on k=9 -> then L0 = 0 on k=9, L0 ^ (A&B) = 1 on k=8!),
#     AND CHECK IF {k=9} vs {k=7 & fi==0} IS AFFINELY SEPARABLE ON X28!!
#   HOLD EVERYTHING!! Let's check BOTH:
#   (a) What is the MINIMUM weight on k=7 of an affine function L_nine(X28) that is 1 on all 12 k=9 rows?
#   (b) Even better: if A=0 on k=9 (12 rows), A has 27-12 = 15-dim nullspace on X26!
#       For any A in that nullspace: on the subset S_A = {k=8 : A==1}, B is FREE on {k=8 : A==0},
#       AND L0 MUST be 0 on k=9 AND 1 on {k=8 : A==0}!!
#       WAIT: Since k=9 (12 rows) + {k=8 : A==0} (~25 rows) = ~37 rows > 27, L0 exists iff #{k=8 : A==0} <= 15 (i.e. A==1 on >= 36 of 51 k=8 rows)!
#       That's ALREADY how rank-1 PRE_FI works (A==0 on <= 15 of k=8, B==0 on <= 15 of k=8, and A&B==1 on the rest)!

# First let's check: how low-weight on k=7 can L_nine(X28) (with L_nine==1 on all 12 k=9 rows) be?
part9, nulls9 = gf2_rank_nulls(X28[is9], np.ones(12, dtype=np.int64))
print(f"\nAffine space of L_nine (==1 on all 12 k=9 rows) on X28: dim = {len(nulls9)}")
# Sample 50,000 random L_nine (and greedy descent!) to find minimum weight on k=7!
rng = np.random.default_rng(42)
# Matrix of nulls evaluated on k=7 (192 rows x d)
M_part = _mask_eval(X28[is7], part9)
M_null = np.array([_mask_eval(X28[is7], nm) for nm in nulls9], dtype=np.uint8)  # d x 192
d9 = len(nulls9)
best_w9 = 999; best_mask9 = None
# Random search + coordinate descent
for trial in range(2000):
    c = rng.integers(0, 2, size=d9, dtype=np.uint8)
    vec = M_part.copy()
    for i in range(d9):
        if c[i]: vec ^= M_null[i]
    w = int(vec.sum())
    # greedy 1-flip descent
    improved = True
    while improved:
        improved = False
        for i in range(d9):
            w2 = int((vec ^ M_null[i]).sum())
            if w2 < w:
                vec ^= M_null[i]; c[i] ^= 1; w = w2; improved = True
    if w < best_w9:
        best_w9 = w
        mm = part9
        for i in range(d9):
            if c[i]: mm ^= nulls9[i]
        best_mask9 = mm
print(f"Minimum weight on k=7 of affine L_nine(X28)==1 on k=9: {best_w9} / 192!")

# NOW CHECK THE EXACT SAME THING FOR PRE_EIGHT (k=8, 51 rows)!!
# Wait: can an affine L_eight(X27) be 1 on all 51 k=8 rows?! Let's check!
p8_28, n8_28 = gf2_rank_nulls(X28[is8], np.ones(51, dtype=np.int64))
print(f"Affine L_eight==1 on all 51 k=8 rows (X28)? {p8_28 is not None} (trivial 1 always works, dim={len(n8_28)})")

# NOW TEST IF PRE_EIGHT CAN BE RANK-1 ON X27 (27 bits: joint+c2+c3!) OR X28!
# On current PRE_FI (fi_cur == 1): 51 k=8 rows + 86 k=7 rows = 137 rows.
# We want L0 ^ (A & B) == is8 on {fi_cur == 1} using X27 (or X28)!
# Trick: if L0 ^ (A & B) == is8 on S = {fi_cur == 1}:
#   Notice L0 ^ (A & B) = 1 on k=8 (51 rows) and 0 on k7_1 = {k=7 & fi_cur==1} (86 rows)!
#   Wait: on A==0, L0 MUST equal is8! So {x in S : A(x)==0} MUST be affinely separable for is8 on X27!
#   Wait: even simpler! Complement it: is8_bar = 1 - is8 (0 on k=8, 1 on k7_1).
#   Find an affine form A on X27 that equals 0 on as few k=8 rows as possible OR equals 0 on almost all k=7 rows?!
#   Wait: if (A & B) = is8 ^ L0:
#     Case 1: L0 = 0 (pure product A & B == is8 on S!):
#       Then A == 1 AND B == 1 on ALL 51 k=8 rows!!
#       Let's check dim of {A on X28 : A == 1 on all 51 k=8 rows}!
#       Already checked: len(n8_28)!! If len(n8_28) == 0, only constant 1 is 1 on all 51 k=8 rows!
print(f"Nullspace of X28[is8] (51 rows x 29 cols): dim = {len(n8_28)}")
# What about X28[is9] (12 rows)? dim = 17!
# What about finding a BETTER PRE_FI = L0 ^ (A & B) on X26 (or X27) where:
#   (1) PRE_NINE is AFFINE on X28 (saves -1.0 T!!), OR
#   (2) PRE_EIGHT is RANK-1 on X27 (saves -1.0 T!!)!
# Wait: how to test if rank-1 PRE_FI exists for our best_mask9 (which ONLY forbids best_w9 k=7 rows from fi==0)?!
# On S_req = is9 (tgt=0, 12 rows) U is8 (tgt=1, 51 rows) U (is7 & L_nine==1) (tgt=1, best_w9 rows):
# Total constrained rows = 12 + 51 + best_w9!
# If fi = L0 ^ (A & B) = 1 on (is8 U bad_k7) and 0 on is9:
# Equivalently, ~fi = ~L0 ^ (A & B) = 1 on is9 (12 rows!) and 0 on S1 = (is8 U bad_k7)!
# Wait: if L0 = 1 (i.e. ~fi = A & B, PURE PRODUCT!!), then we ONLY need:
#   A == 1 on is9 (12 rows) AND B == 1 on is9 (12 rows), AND for every x in S1, A(x)==0 OR B(x)==0!!
#   HOLD EVERYTHING!! CHECK IF ~fi = A & B (PURE PRODUCT ON X26!) CAN BE 1 ON is9 (12 rows) AND 0 ON is8 (51 rows) + ALL bad_k7!!
#   Wait: on X26 (27 cols), {A : A==1 on is9} has dim 27 - 12 = 15 (ONLY 32,768 VECTORS!! WE CAN EXHAUSTIVELY ENUMERATE ALL 32,768!!)!!

p9_26, n9_26 = gf2_rank_nulls(X26[is9], np.ones(12, dtype=np.int64))
print(f"\nEXHAUSTIVE ENUMERATION of all 2^{len(n9_26)} affine A(X26) == 1 on all 12 k=9 rows!!")
d26 = len(n9_26)
# Evaluate all 2^d26 forms on is8 (51 rows) and is7 (192 rows)!
# Pack is8 into uint64 (51 bits!), is7 into 3 uint64s!
base8 = 0
for idx, r in enumerate(np.where(is8)[0]):
    if _mask_eval(X26[r:r+1], p9_26)[0]: base8 |= (1 << idx)
n8_bits = []
for nm in n9_26:
    v = 0
    ev = _mask_eval(X26[is8], nm)
    for idx in range(51):
        if ev[idx]: v |= (1 << idx)
    n8_bits.append(v)

# Find ALL pairs (A, B) with (A_on_8 & B_on_8) == 0 -> then fi = 1 ^ (A & B) = 0 on k=9, 1 on ALL k=8!
# AND for each such A, check how many k=7 rows have A(x) == 1 (meaning fi==0 ONLY on A==1 & B==1, which is TINY!!)!
# Wait: EVEN BETTER!! If A & B == 0 on k=8, then fi = 1 ^ (A & B) = 0 ONLY when A==1 AND B==1!
# So #{k=7 : fi == 0} = #{k=7 : A==1 AND B==1}!!
# IF #{k=7 : A==1 AND B==1} <= 16, THEN PRE_NINE IS *AUTOMATICALLY* AFFINE ON X28 (-1.00 T!!),
# AND EVEN BETTER: WHAT IF #{k=7 : A==1 AND B==1} == 0?! THEN PRE_NINE IS *CONSTANT 1* (-2.00 T!! NO, k=9 vs k=7 IS ALREADY SEPARATED BY PRE_FI ALONE!!)!
# WAIT A SECOND!! STOP EVERYTHING!!
# CHECK IF #{k=7 : A==1 & B==1} == 0 OR <= 16 RIGHT NOW!!

# Gray code / vectorized enumeration of all 2^d26 values on is8 (uint64) and is7 (weight)!
N_all = 1 << d26
vals8 = np.zeros(N_all, dtype=np.uint64)
vals8[0] = base8
for b in range(d26):
    step = 1 << b
    vals8[step:2*step] = vals8[:step] ^ np.uint64(n8_bits[b])

# Compute popcount on is8! If A has popcount w8 on is8, B only needs to vanish on those w8 bits!
# Wait: if w8 == 0, A ALONE separates k=9 from ALL k=8!!
min_w8 = min(int(bin(int(v)).count('1')) for v in vals8)
print(f"Minimum weight on k=8 (51 rows) of A(X26)==1 on k=9: {min_w8}")

# Collect low-weight A on is8 (say popcount <= 22) and check pairs (A, B) with (vA & vB) == 0!
# Better: for EACH A with popcount on is8 <= 18, check if there exists B in span(n9_26) with B == 1 on k=9 and B == 0 on {k=8 : A==1}!
# Wait: that's a linear system on X26[is9 U {k=8 : A==1}]!
low_idx = [i for i in range(N_all) if bin(int(vals8[i])).count('1') <= 18]
print(f"Number of A(X26)==1 on k=9 with <= 18 hits on k=8: {len(low_idx)}")

# Precompute X26 on is7 as 3 uint64 arrays for fast popcount!
ev7_base = _mask_eval(X26[is7], p9_26)
ev7_nulls = np.array([_mask_eval(X26[is7], nm) for nm in n9_26], dtype=np.uint8)

def mask_from_idx(idx):
    mm = p9_26
    for b in range(d26):
        if (idx >> b) & 1: mm ^= n9_26[b]
    return mm

best_k7_fi0 = (999, None, None)
affine_nine_found = None
for idx in low_idx:
    v8 = int(vals8[idx])
    # Rows of is8 where A == 1
    hit8 = [r for i8, r in enumerate(np.where(is8)[0]) if (v8 >> i8) & 1]
    # Solve B(X26) == 1 on is9 and 0 on hit8!
    rows_b = np.concatenate([np.where(is9)[0], np.array(hit8, dtype=np.int64)])
    tgt_b = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(len(hit8), dtype=np.int64)])
    pb, nb = gf2_rank_nulls(X26[rows_b], tgt_b)
    if pb is None:
        continue
    # A(is7)
    mA = mask_from_idx(idx)
    a7 = _mask_eval(X26[is7], mA)
    # Try B = pb (and random combos of nb!) to minimize #{k=7 : A==1 & B==1} AND check if PRE_NINE is affine on X28!!
    for trial in range(min(32, 1 << len(nb))):
        mB = pb
        for bi in range(len(nb)):
            if (trial >> bi) & 1: mB ^= nb[bi]
        b7 = _mask_eval(X26[is7], mB)
        k7_0 = a7 & b7
        cnt = int(k7_0.sum())
        if cnt < best_k7_fi0[0]:
            best_k7_fi0 = (cnt, mA, mB)
        # Check if PRE_NINE is AFFINE on X28!!
        if cnt <= 40:
            rows9 = np.concatenate([np.where(is9)[0], np.where(is7)[0][k7_0 == 1]])
            tgt9 = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(cnt, dtype=np.int64)])
            sol9 = solve_affine_gf2(X28[rows9], tgt9)
            if sol9 is not None:
                affine_nine_found = (cnt, mA, mB, sol9)
                print(f"!!! JACKPOT !!! AFFINE PRE_NINE FOUND (-1.00 T!!): k7_on_fi0={cnt}, A={mA}, B={mB}, L_nine={sol9}!")
                break
    if affine_nine_found:
        break

print(f"Best pure-product ~fi = A&B on X26: min k7_on_fi0 = {best_k7_fi0[0]} (A={best_k7_fi0[1]}, B={best_k7_fi0[2]})")
print(f"Done in {time.time()-t0:.2f}s")
