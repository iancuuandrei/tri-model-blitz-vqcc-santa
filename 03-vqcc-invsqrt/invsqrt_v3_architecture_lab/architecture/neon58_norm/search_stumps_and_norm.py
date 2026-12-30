"""Search for:
1. FOLD_K reverse: 2-product cubic stump L0 ^ w & (v ^ A & B) for [k >= 8] on 255 rows (28 vars) -> cuts FOLD_K reverse 9.0 -> 7.0 T (-2.0 T)!
   Also check [k == 9] = A & B & L_9 and [k == 8] cubic stump -> 8.0 T (-1.0 T)!
   Also check alternative PRE_FI = A & B (1 T) that makes [k == 8] on fi==1 rank-1 or affine -> 7.0-8.0 T!
2. END.class: 2-product cubic stump for [k >= 8] on 255 rows of post (30 vars) -> cuts END.class + router by -2.5 T!
   Also check if p9 ([k!=9] on 63 rows of post) is AFFINE (0 T instead of 1 T)!
"""
import sys, time, random
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import low_carries, _pack, PRE_FI, _fi_from_masks, projection
from rare import cols
from prefix import compact, solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128

pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre += low_carries(pre)  # 28 bits!
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits!

def search_cubic_stump(columns, target, name, trials_w=8000, trials_a=60, seed=42):
    """Find L0 ^ (w & (v ^ (A & B))) == target!
    How?
    1. Pick random linear form w.
    2. On {w == 0}, target MUST BE AFFINE (target == L0 on {w == 0})!
       Note: If {w == 0} has <= ~28 rows? No, random w has ~127 rows on {w == 0}, probability affine is 0!
       WAIT A SECOND!! HOW DID POST_Q2_STUMP WORK?!
       In POST_Q2_STUMP, POST_Q2 ONLY ran on the 132 rows of {POST_Q1 == 1}, AND w2 had {w2 == 0} where target == L0!
       Wait: if {w == 0} has ~127 rows, target == L0 ONLY happens if L0 is CONSTANT (e.g., 0!) on {w == 0},
       meaning w == 1 on ALL positive rows {target == 1}!!
       OH!! CHECK THAT!!
       When L0 == 0 (or affine on {w==0}):
       - If L0 == 0: w MUST be 1 on ALL positive rows {target == 1} (for k>=8, 63 rows > 29 cols, so dim=0).
       - If target is ONLY 0/1 on a SUBSET of <= 130 rows, wait: how did POST_Q2_STUMP work on 132 rows?!
       LET'S INSPECT POST_Q2_STUMP AND PRE_EIGHT RIGHT NOW!!"""
    pass

# First inspect PRE_EIGHT and POST_Q2_STUMP to see HOW they work!
from scale import PRE_EIGHT, PRE_NINE, POST_Q1, POST_Q2_STUMP, _mask_eval
X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)

fi = _fi_from_masks(28, PRE_FI)
fi_v = projection(pre, fi)
print("PRE_FI stats: fi==0 rows:", int(np.sum(fi_v==0)), "(k=9:", int(np.sum((fi_v==0)&(k_orig==9))), ", k=8:", int(np.sum((fi_v==0)&(k_orig==8))), ", k=7:", int(np.sum((fi_v==0)&(k_orig==7))), ")")
print("PRE_FI stats: fi==1 rows:", int(np.sum(fi_v==1)), "(k=9:", int(np.sum((fi_v==1)&(k_orig==9))), ", k=8:", int(np.sum((fi_v==1)&(k_orig==8))), ", k=7:", int(np.sum((fi_v==1)&(k_orig==7))), ")")

l, w, v_m, A_m, B_m = PRE_EIGHT
X_pre26 = X_pre[:, :27]
w_v = _mask_eval(X_pre26, w)
idx1 = fi_v == 1
print("PRE_EIGHT on fi==1: w==0 count:", int(np.sum(w_v[idx1]==0)), "(k=8:", int(np.sum((w_v[idx1]==0)&(k_orig[idx1]==8))), "), w==1 count:", int(np.sum(w_v[idx1]==1)), "(k=8:", int(np.sum((w_v[idx1]==1)&(k_orig[idx1]==8))), ")")
# Check if L0 == k_orig==8 on w==0!
l_v = _mask_eval(X_pre26, l)
print("PRE_EIGHT l==target on w==0&fi==1:", np.array_equal(l_v[idx1 & (w_v==0)], (k_orig[idx1 & (w_v==0)] == 8).astype(int)))
# Check how many rows are in w==0&fi==1:
print("  Wait: w==0 & fi==1 has ONLY", int(np.sum(idx1 & (w_v==0))), "rows! And A&B splits w==1 & fi==1 (", int(np.sum(idx1 & (w_v==1))), "rows)!")

q1 = _fi_from_masks(30, POST_Q1)
q1_v = projection(post, q1)
L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
w2_v = _mask_eval(X_post, w2_m)
idxp = q1_v == 1
print("\nPOST_Q1 stats: q1==1 rows:", int(np.sum(idxp)), "(k>=8:", int(np.sum(idxp & (k_orig>=8))), ")")
print("POST_Q2_STUMP on q1==1: w2==0 count:", int(np.sum(idxp & (w2_v==0))), "(k>=8:", int(np.sum(idxp & (w2_v==0) & (k_orig>=8))), "), w2==1 count:", int(np.sum(idxp & (w2_v==1))), "(k>=8:", int(np.sum(idxp & (w2_v==1) & (k_orig>=8))), ")")

# OH!! LOOK HOW GENIUS THAT IS!!
# Check if p9 ([k!=9] on 63 rows of post) is affine!
idx63 = k_orig >= 8
xx63, z63, one63 = compact([c[idx63] for c in post], (k_orig[idx63] != 9).astype(int))
print("\nPOST p9 (k!=9 on 63 rows, 30 vars) affine?", solve([one63] + xx63, z63) is not None)

# NOW TEST OUR KILLER IDEA FOR FOLD_K REVERSE (9.0 T -> 7.0 T or 8.0 T!!):
# Idea 1: Can we find a SINGLE rank-1 quadratic fi = A & B (1 T) on 28 vars (pre) such that:
#   - fi == 1 on ALL 12 k==9 rows, fi == 0 on ALL 51 k==8 rows, AND
#   - fi == 1 on as FEW k==7 rows as possible (so k==9 on fi==1 is AFFINE -> 0 extra products -> saves 1.0 T!!)?!
# Let's test! Earlier we saw: affine forms A == 1 on all 12 k==9 rows have dim = 17!
# Even better: require A == 1 on all 12 k==9 rows AND check how few k==7 + k==8 rows have A==1 and B==1!
def row_null_part(M_mat, rhs):
    R, C = M_mat.shape
    rows = []
    for r in range(R):
        vv = 0
        for c in range(C):
            if M_mat[r, c]: vv |= (1 << c)
        if rhs[r]: vv |= (1 << C)
        rows.append(vv)
    pivs = {}
    for vv in rows:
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
    nulls = []
    for fc in free_cols:
        vec = (1 << fc) | sum((1 << p) for p, vv in pivs.items() if (vv >> fc) & 1)
        nulls.append(vec)
    return part, nulls

pos9 = np.flatnonzero(k_orig == 9)
pos8 = np.flatnonzero(k_orig == 8)
pos7 = np.flatnonzero(k_orig == 7)
part9, nulls9 = row_null_part(X_pre[pos9], np.ones(len(pos9), dtype=int))
print(f"\nFOLD_K Idea 1: affine forms ==1 on all 12 k==9 rows: dim={len(nulls9)}")

# Precompute bitsets for all 29 cols on pos8 (51) and pos7 (192)
cols8 = [_pack(X_pre[pos8, c]) for c in range(29)]
cols7 = [_pack(X_pre[pos7, c]) for c in range(29)]
def eval_pk(vec, cols_pk):
    r = 0; mm = vec
    while mm:
        lsb = mm & -mm
        r ^= cols_pk[lsb.bit_length() - 1]
        mm ^= lsb
    return r

# Search for A in part9 + span(nulls9) with LOW weight on pos8!
# If A has <= 16 ones on pos8, then we can SOLVE LINEARLY for B == 1 on pos9 (12) AND B == 0 on (pos8 & A) (<=16)!!
# WAIT A SECOND!! 12 + 16 = 28 <= 29!! SO B IS GUARANTEED TO EXIST!!
# AND IF B ALSO HAS FEW ONES ON (pos7 & A), THEN (pos9 U (pos7 & A & B)) HAS <= 28 ROWS -> AFFINE!!
rng = random.Random(42)
best_A = []
for _ in range(50000):
    a = part9
    for nv in nulls9:
        if rng.getrandbits(1): a ^= nv
    w8 = eval_pk(a, cols8).bit_count()
    if w8 <= 16:
        best_A.append((w8, a))
best_A.sort()
print(f"Found {len(best_A)} A's with <=16 ones on pos8 (best w8={best_A[0][0] if best_A else None})!")
# For the best A's, solve for B == 1 on pos9 and B == 0 on (pos8 & A), and check if k==9 is AFFINE on {A&B == 1}!
found_aff9 = None
for w8, a in best_A[:400]:
    m8 = eval_pk(a, cols8)
    m7 = eval_pk(a, cols7)
    idx8_hit = [pos8[i] for i in range(len(pos8)) if (m8 >> i) & 1]
    sub_rows = np.concatenate([pos9, np.array(idx8_hit, dtype=int)]) if idx8_hit else pos9
    sub_rhs = np.concatenate([np.ones(len(pos9), dtype=int), np.zeros(len(idx8_hit), dtype=int)]) if idx8_hit else np.ones(len(pos9), dtype=int)
    pB, nB = row_null_part(X_pre[sub_rows], sub_rhs)
    if pB is None: continue
    # Try samples of B in pB + span(nB) to minimize (m7 & eval_pk(B, cols7)).bit_count()!
    for it in range(min(1 << len(nB), 256)):
        b = pB
        for bi, nv in enumerate(nB):
            if (it >> bi) & 1 if len(nB) <= 8 else rng.getrandbits(1):
                b ^= nv
        hit7 = m7 & eval_pk(b, cols7)
        c7 = hit7.bit_count()
        if c7 <= 22:
            # Check if k==9 is AFFINE on pos9 U hit7!
            idx7_hit = [pos7[i] for i in range(len(pos7)) if (hit7 >> i) & 1]
            s_rows = np.concatenate([pos9, np.array(idx7_hit, dtype=int)]) if idx7_hit else pos9
            s_rhs = np.concatenate([np.ones(len(pos9), dtype=int), np.zeros(len(idx7_hit), dtype=int)]) if idx7_hit else np.ones(len(pos9), dtype=int)
            pL, _ = row_null_part(X_pre[s_rows], s_rhs)
            if pL is not None:
                found_aff9 = (c7, a, b, pL)
                print(f"*** JACKPOT! fi = A & B has ONLY {c7} k=7 hits, 0 k=8 hits, 12 k=9 hits, AND L_9 is AFFINE!! ***")
                print(f"    A={a}, B={b}, L_9={pL}")
                break
    if found_aff9: break

# ALSO check Idea 2: On the 255 rows of pre (28 vars), can we find a cubic stump L0 ^ w & (v ^ A & B)
# for [k == 8] on {fi == 0} (after our new fi!) OR for [k >= 8] on ALL 255 rows?!
# Wait: for cubic stump on S rows (e.g. 255 rows or 243 rows):
# We need w such that target is AFFINE on {w == 0} (requires {w == 0} to have <= ~28 rows? NO!
# Wait: look at PRE_EIGHT above! Let's see how many rows w==0 had in PRE_EIGHT and POST_Q2_STUMP!)
