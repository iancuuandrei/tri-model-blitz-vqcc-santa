"""EXACT SOLVER for -1.00 T (and -2.00 T!) win in Reverse FOLD_K (scale.py):
Goal: find (PRE_FI, PRE_NINE_AFFINE, PRE_EIGHT) on X26 (joint+c2) / X28 (joint+c2+c3+c4) such that:
  1. PRE_FI = L0 ^ (A & B) on X26 separates k=9 (fi=0) from k=8 (fi=1)
  2. PRE_NINE is AFFINE (0 ANDs for t -> ccx(e, L_nine, g) = 1.00 T instead of 2.00 T -> SAVES -1.00 T!!)
  3. PRE_EIGHT on X26 (fi==1) is <= 3.00 T cubic stump (or 2.00 T rank-1 -> SAVES -2.00 T!!)
"""
import sys, time
import numpy as np
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')

from exception import adjust_pre_div2
from scale import low_carries, _mask_eval
from rare import cols

t0 = time.time()
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre25 = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
lc = low_carries(pre25)  # [c2, c3, c4]
X28 = np.column_stack([np.ones(255, dtype=np.int64)] + pre25 + lc)  # 255 x 29
X26 = X28[:, :27]  # 255 x 27 (const + 25 + c2)

is7 = (k_orig == 7)  # 192
is8 = (k_orig == 8)  # 51
is9 = (k_orig == 9)  # 12
idx7 = np.where(is7)[0]
idx8 = np.where(is8)[0]
idx9 = np.where(is9)[0]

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
    m = X_mat.shape[1]
    bas = {}; nulls = []
    for j in range(m):
        w = pack_col(X_mat[:, j])
        mm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b
        else: nulls.append(mm)
    sol = 0; z = pack_col(y)
    while z:
        p = z.bit_length() - 1
        if p not in bas: return None, []
        a, b = bas[p]; sol ^= b; z ^= a
    return sol, nulls

def find_stump(X_mat, rows, y_rows, trials=4000, seed=7):
    """Find cubic stump L0 ^ (w & (v ^ (A & B))) on X_mat[rows] matching y_rows (0/1).
    Returns (L0, w, v, A, B) or None! Also checks rank-1 (L0, A, B) first!"""
    Xm = X_mat[rows]
    yr = y_rows.astype(np.int64)
    n, m = Xm.shape
    # Quick check: affine?
    s0 = solve_affine_gf2(Xm, yr)
    if s0 is not None:
        return ("AFFINE", s0)
    rng = np.random.default_rng(seed)
    # Check rank-1 L0 ^ (A & B):
    # Pick random linear form w; if w==0 side is affine-separable (solve L0 on w==0), then on w==1 side
    # we need A&B == yr^L0 -> Wait: for cubic stump L0 ^ (w & (v ^ (A & B))):
    # On w==0: L0 == yr (affine!). So we ONLY need a hyperplane w such that {w==0} is affine-separable for yr!
    # Wait: that's the EXACT construction of POST_Q2_STUMP and PRE_EIGHT!!
    # How to find w such that {w==0} is affine-separable AND {w==1} is rank-1 (v ^ (A & B))?!
    # If {w==0} has <= m rows, it's almost always affine-separable! Wait: on {w==1}, we need rank-1:
    # i.e. another hyperplane A such that {w==1, A==0} is affine-separable (gives v!), AND {w==1, A==1} is affine-separable (gives v^B!)!
    # WAIT A SECOND! Even faster: on n rows, pick random w (or low-weight on one class):
    # We need (1) affine sol L0 on {w==0} (so #{w==0} <= ~m-1 works reliably, OR if one class has fewer rows, pick w==1 on most of the small class!).
    # Wait: for PRE_EIGHT: yr==1 on k=8 (51 rows), yr==0 on k=7_1 (K7 rows).
    # We want {w==0} to be affine-separable for yr -> easy if w==0 has ONLY k=7 rows (L0=0!), OR <= 26 total rows!
    # Look at PRE_EIGHT in scale.py: let's check how fusion36's PRE_EIGHT splits rows!
    pos_idx = np.where(yr == 1)[0]
    neg_idx = np.where(yr == 0)[0]
    # Strategy: sample w that vanishes on ~half of pos_idx? No: sample w = solve(Xm[sub], 0) for random subsets of size m-2!
    # Wait: better yet, to make {w==0} affine-separable for yr, pick L0 first, compute e = yr ^ L0;
    # we need w == 1 on ALL rows where e == 1! Wait: if w == 1 on all rows where e == 1, then on {w==0}, e == 0 (affine L0 matches!).
    # Even simpler: check rank-1 AND cubic stump via random affine L0 + minimal weight!
    # First check rank-1: L0 ^ (A & B) == yr  <=>  exists L0, A, B s.t. e = yr ^ L0 = A & B!
    # That means A == 1 on ALL {e == 1}, B == 1 on ALL {e == 1}, and A & B == 0 on ALL {e == 0}!
    # So we want L0 making #{e == 1} SMALL (<= ~24) OR #{e == 0} SMALL!
    # For cubic stump: L0 ^ (w & (v ^ (A & B))) == yr  <=>  on {w == 0}, yr == L0; on {w == 1}, yr ^ L0 = v ^ (A & B)!
    # Notice: if we pick w FIRST such that {w == 1} is SMALL (<= 45 rows? No, {w==0} must be affine-separable, so {w==0} can be ANY set where yr == L0!).
    # Thus pick L0 FIRST? No, if you pick w FIRST, L0 MUST satisfy L0 == yr on {w == 0} -> requires |{w==0}| <= ~26!
    # Wait: if n <= 130, a random w has |{w==0}| ~ 65 >> 27 (NEVER affine-separable!) UNLESS w is biased!
    # HOW did fusion36's PRE_EIGHT work on 127 rows?! Let's inspect fusion36's PRE_EIGHT first!
    return None

# Inspect fusion36's PRE_EIGHT!
from scale import PRE_FI, PRE_NINE, PRE_EIGHT
fi_f = _mask_eval(X26, PRE_FI[0]) ^ (_mask_eval(X26, PRE_FI[1]) & _mask_eval(X26, PRE_FI[2]))
l, w, pv, A, B = PRE_EIGHT
m1 = (fi_f == 1)
print("=== Inspecting fusion36 PRE_EIGHT on fi==1 (127 rows: 51 k=8, 76 k=7) ===")
ev_l = _mask_eval(X26[m1], l)
ev_w = _mask_eval(X26[m1], w)
ev_v = _mask_eval(X26[m1], pv)
ev_A = _mask_eval(X26[m1], A)
ev_B = _mask_eval(X26[m1], B)
y8 = is8[m1].astype(np.int64)
print(f"  w==0: {(ev_w==0).sum()} rows (k8={((ev_w==0)&(y8==1)).sum()}, k7={((ev_w==0)&(y8==0)).sum()})")
print(f"  w==1: {(ev_w==1).sum()} rows (k8={((ev_w==1)&(y8==1)).sum()}, k7={((ev_w==1)&(y8==0)).sum()})")
m_w1 = (ev_w == 1)
print(f"  on w==1, A==0: {(ev_A[m_w1]==0).sum()}, A==1: {(ev_A[m_w1]==1).sum()}")
print(f"  on w==1, (v^l^y8)==1 count: {((ev_v^ev_l^y8)[m_w1]==1).sum()}, A&B==1 count: {(ev_A[m_w1]&ev_B[m_w1]).sum()}")

# OH!! LOOK AT THAT!! Look at why fusion36's PRE_EIGHT worked on 127 rows:
# Let's see how many rows have w==0 vs w==1!
# AND AT THE SAME TIME: exhaustively search ALL pure-product ~fi = A & B on X26 for AFFINE PRE_NINE!!
p9_26, n9_26 = gf2_rank_nulls(X26[is9], np.ones(12, dtype=np.int64))
d26 = len(n9_26)
base8 = 0
for i8, r in enumerate(idx8):
    if _mask_eval(X26[r:r+1], p9_26)[0]: base8 |= (1 << i8)
n8_bits = []
for nm in n9_26:
    vv = 0
    ev = _mask_eval(X26[idx8], nm)
    for i8 in range(51):
        if ev[i8]: vv |= (1 << i8)
    n8_bits.append(vv)

N_all = 1 << d26
vals8 = np.zeros(N_all, dtype=np.uint64)
vals8[0] = base8
for b in range(d26):
    step = 1 << b
    vals8[step:2*step] = vals8[:step] ^ np.uint64(n8_bits[b])

# Sort low-weight A on is8 (up to 15 hits -> dim(B) >= 27-12-15 = 0!)
low_idx = sorted([i for i in range(N_all) if bin(int(vals8[i])).count('1') <= 15],
                 key=lambda i: bin(int(vals8[i])).count('1'))
print(f"\nExhaustively checking {len(low_idx)} A forms (w8 <= 15) over ALL B for AFFINE PRE_NINE...")
found_aff = []
min_k7 = 999
for idx in low_idx:
    v8 = int(vals8[idx])
    hit8 = [r for i8, r in enumerate(idx8) if (v8 >> i8) & 1]
    rows_b = np.concatenate([idx9, np.array(hit8, dtype=np.int64)])
    tgt_b = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(len(hit8), dtype=np.int64)])
    pb, nb = gf2_rank_nulls(X26[rows_b], tgt_b)
    if pb is None: continue
    mA = p9_26
    for b in range(d26):
        if (idx >> b) & 1: mA ^= n9_26[b]
    a7 = _mask_eval(X26[idx7], mA)
    # Enumerate ALL 2^len(nb) values of B! (len(nb) <= 7 -> <= 128!)
    nb_ev = [_mask_eval(X26[idx7], nm) for nm in nb]
    b_base = _mask_eval(X26[idx7], pb)
    for mask_b in range(1 << len(nb)):
        b7 = b_base.copy()
        for bi in range(len(nb)):
            if (mask_b >> bi) & 1: b7 ^= nb_ev[bi]
        k7_0 = a7 & b7
        cnt = int(k7_0.sum())
        if cnt < min_k7:
            min_k7 = cnt
        if cnt <= 28:
            rows9 = np.concatenate([idx9, idx7[k7_0 == 1]])
            tgt9 = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(cnt, dtype=np.int64)])
            sol9 = solve_affine_gf2(X28[rows9], tgt9)
            if sol9 is not None:
                mB = pb
                for bi in range(len(nb)):
                    if (mask_b >> bi) & 1: mB ^= nb[bi]
                found_aff.append((cnt, mA, mB, sol9))
                if len(found_aff) <= 5:
                    print(f"  !!! AFFINE PRE_NINE !!! k7_on_fi0={cnt}, A={mA}, B={mB}, L_nine={sol9}")
    if len(found_aff) >= 20:
        break

print(f"Min k7_on_fi0 found = {min_k7}, total AFFINE PRE_NINE found = {len(found_aff)} (t={time.time()-t0:.2f}s)")
