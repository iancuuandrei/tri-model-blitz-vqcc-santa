import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack, POST_Q1, POST_Q2_STUMP, _fi_from_masks, projection
from prefix import solve
from logic import factors

# ==================================================================
# PART 1: UNSCALE SEARCH (x=1..255, 30 signals)
# ==================================================================
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits
n = len(post)
pk = [_pack(b) for b in post]
one255 = (1 << 255) - 1
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
all_aff = [one255] + pk

def solve_subset(subset_mask, target_mask):
    basis = {}
    nulls = []
    for j, col in enumerate(all_aff):
        w = col & subset_mask
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = target_mask & subset_mask
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, []
        a, b = basis[p]
        z ^= a; part ^= b
    return part, nulls

def eval_aff(mask):
    res = 0
    m = mask
    while m:
        lsb = m & -m
        res ^= all_aff[lsb.bit_length() - 1]
        m ^= lsb
    return res

print("=== PART 1A: Affine rank of x=1..63 and x=1..255 ===")
_, nulls63 = solve_subset(mask63, 0)
print(f"  x=1..63 affine nullity = {len(nulls63)} (rank = {31 - len(nulls63)})")
# Wait: if nullity > 0, EVERY nonzero vector in nulls63 is a linear form == 0 on ALL 63 rows of k>=8!
for idx, nm in enumerate(nulls63):
    vec = eval_aff(nm)
    zeros_on_192 = ((~vec) & mask192).bit_count()
    ones_on_192 = (vec & mask192).bit_count()
    print(f"    null63[{idx}]: mask={nm}, ones on k=7: {ones_on_192}/192, zeros on k=7: {zeros_on_192}/192")

# Check POST_Q1 current fp:
q1_cur = _pack(projection(post, _fi_from_masks(n, POST_Q1)))
print(f"  Current POST_Q1: ones on k>=8 = {(q1_cur & mask63).bit_count()}/63, fp on k=7 = {(q1_cur & mask192).bit_count()}/192")

print("\n=== PART 1B: Search rank-1 q1 + rank-1 q2 (saves 1.5 T!) ===")
rng = random.Random(2026)
t0 = time.time()
cands = []
# Method 1: random linear A, solve L0=1 on (mask63 & ~A), L1=1 on (mask63 & A)
# Notice: if we pick A from span of 30 vars so that s0 = mask63 & ~A has size <= 31 and s1 has size <= 32,
# actually try ANY random A with |s0| <= 31 (or try both sides!).
# Better: pick a random subset S0 of size 31 from {0..62} — wait, we want A to be affine!
# Even better: pick random A; solve L0=1 on s0 and L1=1 on s1. Since rank of 31 cols is 31, if |s0|<=31 AND |s1|<=32 it succeeds ~50% of the time if |s0|=31!
hits_q1 = 0
for trial in range(4000):
    am = rng.getrandbits(n + 1)
    if am < 2: continue
    A = eval_aff(am)
    s0 = mask63 & ~A
    s1 = mask63 & A
    c0, c1 = s0.bit_count(), s1.bit_count()
    if c0 > 32 or c1 > 32: continue
    p0, n0 = solve_subset(s0, s0)
    if p0 is None: continue
    p1, n1 = solve_subset(s1, s1)
    if p1 is None: continue
    hits_q1 += 1
    # Check fp for particular + small nullspace tweaks
    L0 = eval_aff(p0)
    L1 = eval_aff(p1)
    q1 = (L0 & ~A) | (L1 & A)
    fp = (q1 & mask192).bit_count()
    cands.append((fp, am, p0, p0 ^ p1, q1))
    # Also try nullspace vectors
    for _ in range(4):
        m0 = p0 ^ (n0[rng.randrange(len(n0))] if n0 else 0)
        m1 = p1 ^ (n1[rng.randrange(len(n1))] if n1 else 0)
        q1t = (eval_aff(m0) & ~A) | (eval_aff(m1) & A)
        fpt = (q1t & mask192).bit_count()
        if fpt < fp:
            fp = fpt
            cands[-1] = (fpt, am, m0, m0 ^ m1, q1t)

cands.sort(key=lambda t: t[0])
print(f"  4000 trials in {time.time()-t0:.2f}s: {hits_q1} valid rank-1 q1s! Top 10 fp: {[t[0] for t in cands[:10]]}")

# ALSO: what if q1 = A & B where A=1 and B=1 on mask63? (Only if nulls63 non-empty!)
# ALSO: what if q1 = 1 ^ (A & B) where A=0 on S0 and B=0 on S1 (S0 union S1 = mask63)?
# Wait: L0=1, L1=1^B is a special case where L0=1, so A=1 on <=30 rows (then B=0 on those rows, leaving fp ~ 144, too big).
# Wait: in our general q1 = (L0 & ~A) | (L1 & A), fp was around ~60-90!
# Now test the best 25 q1 candidates for a RANK-1 q2!
best_r1q2 = None
for idx, (fp, am, m0, mb, q1) in enumerate(cands[:30]):
    surv = mask63 | (q1 & mask192)
    nsurv = surv.bit_count()
    # Try 1000 random A2 to split surv into two affine halves!
    # Wait: for surv to split into two affine halves of size <= 31 each, we need nsurv <= 62!
    # WAIT A SECOND!! nsurv = 63 + fp >= 63!!
    # If nsurv = 63 + fp ~ 115, each half has ~57 rows > 31 columns!
    # Can a random split of 115 rows into ~57 + ~57 EVER be affine on 31 columns?!
    # Probability is ~ 2^-(57-31)*2 = 2^-52 UNLESS there is algebraic structure OR fp is much smaller!
    pass

# WAIT A SECOND! CHECK THE LINEAR DEPENDENCE OF THE 255 ROWS!
# How many of the 255 rows are actually needed? What is the rank of ALL 255 rows?
_, nulls255 = solve_subset(one255, 0)
print(f"  x=1..255 affine nullity = {len(nulls255)} (rank = {31 - len(nulls255)})")

# WAIT! Let's check what POST_Q2_STUMP ACTUALLY IS!
# POST_Q2_STUMP = (L0_base, w2_m, L0_m, La_m, Lb_m) ->
#   q2 = L0_base ^ (w2 & (L0_m ^ (La & Lb)))
# On w2 == 0: q2 = L0_base (AFFINE on surv & ~w2!)
# On w2 == 1: q2 = (L0_base ^ L0_m) ^ (La & Lb) (RANK-1 on surv & w2!)
# AHA!! Look at the size of (surv & ~w2) and (surv & w2) in POST_Q2_STUMP!!
L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
surv_cur = mask63 | (q1_cur & mask192)
W2 = eval_aff(w2_m)
print(f"  Current POST_Q2_STUMP: surv={surv_cur.bit_count()}, surv&~W2={(surv_cur&~W2).bit_count()}, surv&W2={(surv_cur&W2).bit_count()}")
print(f"    (surv&~W2) & k>=8 = {(surv_cur&~W2&mask63).bit_count()}, (surv&W2) & k>=8 = {(surv_cur&W2&mask63).bit_count()}")

# OMG!! STOP EVERYTHING AND LOOK AT THAT!!
# In POST_Q2_STUMP, why did surv&~W2 have <= 31 rows?!
# Because W2 was chosen to be 0 on <=31 rows of surv (so L0_base solves it), AND 1 on ~100 rows?!
# NO! Wait: let's print those numbers AND check if W2 = 0 on MOST of k=7!
# Wait: EVEN BETTER: what if we search for a RANK-1 q1 where (surv & ~W2) <= 31 AND (surv & W2) <= 62?
# Wait: if surv = 63 + fp <= 62? Impossible since 63 > 62!
# UNLESS we ONLY put k>=8 on ONE side of W2 or check if SOME bits of `post` ALREADY separate k=7 from k>=8!
print("\n=== PART 1C: Individual signal bits distribution on k=7 vs k>=8 vs k==9 ===")
for j in range(n):
    c7 = (pk[j] & mask192).bit_count()
    c8 = (pk[j] & mask63).bit_count()
    c9 = (pk[j] & _pack(y_eq9)).bit_count()
    if c8 in (0, 63) or c7 in (0, 192) or c9 in (0, 12) or abs(c8/63 - c7/192) > 0.25:
        print(f"  bit {j:2d}: k=7: {c7:3d}/192 ({c7/192:.2f}), k>=8: {c8:2d}/63 ({c8/63:.2f}), k==9: {c9:2d}/12 ({c9/12:.2f})")

# ==================================================================
# PART 2: EXACT w21 ANALYSIS AT t=12 REVERSE
# ==================================================================
print("\n=== PART 2: w21 EXACT STRUCTURE (191 care states on q15..q21, w20) ===")
# Check which v values have w21 ambiguous!
# Use (v, u) bins from verify_logic.py (192 states vs 191 on full domain — let's check!)
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    w_bit = (acc >= 0).astype(np.int64)
    if t == 12: w21_arr = w_bit
    if t == 11: w20_arr = w_bit; rem12_arr = acc.copy()
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

# Check for each v in 0..127 what (w20, w21) pairs occur!
pairs_by_v = [set() for _ in range(128)]
for vv, b20, b21 in zip(v_arr, w20_arr, w21_arr):
    pairs_by_v[int(vv)].add((int(b20), int(b21)))

n_fixed0 = sum(1 for s in pairs_by_v if all(b21 == 0 for _, b21 in s))
n_fixed1 = sum(1 for s in pairs_by_v if all(b21 == 1 for _, b21 in s))
n_amb = sum(1 for s in pairs_by_v if len({b21 for _, b21 in s}) == 2)
amb_patterns = set(frozenset(s) for s in pairs_by_v if len({b21 for _, b21 in s}) == 2)
print(f"  v breakdown: fixed0={n_fixed0}, fixed1={n_fixed1}, ambiguous={n_amb}")
print(f"  ambiguous (w20, w21) patterns: {amb_patterns}")
# Check ALL patterns of (w20, w21) across the 128 values of v!
from collections import Counter
print("  all patterns:", Counter(tuple(sorted(s)) for s in pairs_by_v))
