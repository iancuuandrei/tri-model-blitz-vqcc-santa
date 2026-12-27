"""Search for:
1. A 2-T Half 0 (zero-leaf w2_0 whose active leaf is AFFINE -> saves -1.00 T!) on work_cr's PRE_FI AND on unbalanced PRE_FI!
2. A 1-T Half 0 (entire Half 0 is AFFINE -> saves -2.00 T!) on unbalanced PRE_FI = 1 ^ (A & B) scanning ALL 1,125 A candidates!
3. Check if Half 1 (k=8 vs remaining k=7) still fits in 4 T (or 3 T if X[idx8] has a zero-leaf)!
"""
import sys, random
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from rare import cols
from scale import PRE_FI, _mask_eval

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)  # 255 x 26

idx7 = np.where(k_orig == 7)[0]
idx8 = np.where(k_orig == 8)[0]
idx9 = np.where(k_orig == 9)[0]

def pack_rows(M):
    return [sum(int(M[r, c]) << c for c in range(M.shape[1])) for r in range(M.shape[0])]

def gf2_nullspace(M):
    rows = pack_rows(M)
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw; break
            rw ^= pivs[p]
    for p in sorted(pivs.keys()):
        for q in list(pivs.keys()):
            if q > p and ((pivs[q] >> p) & 1):
                pivs[q] ^= pivs[p]
    free = [c for c in range(M.shape[1]) if c not in pivs]
    basis = []
    for f in free:
        vec = 1 << f
        for p, rw in pivs.items():
            if (rw >> f) & 1: vec |= 1 << p
        basis.append(vec)
    return basis

def is_affine(M, y):
    # Check if y (0/1) is in colspace of M: equivalent to no linear combination of rows of M gives 0 while dot with y is 1!
    pivs = {}
    for r in range(M.shape[0]):
        rw = 0
        for c in range(M.shape[1]):
            if M[r, c]: rw |= (1 << c)
        yv = int(y[r])
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = (rw, yv); break
            pr, py = pivs[p]
            rw ^= pr; yv ^= py
        else:
            if yv: return False
    return True

# Fast version using prepacked row ints!
X_rows = pack_rows(X)
def is_affine_idx(row_idxs, y_vals):
    pivs = {}
    for idx, yv in zip(row_idxs, y_vals):
        rw = X_rows[idx]
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = (rw, yv); break
            pr, py = pivs[p]
            rw ^= pr; yv ^= py
        else:
            if yv: return False
    return True

print("Rank of X[idx8] (51 rows):", 26 - len(gf2_nullspace(X[idx8])), "-> zero-leaf for k=8 possible?", len(gf2_nullspace(X[idx8])) > 0)

# 1. Exhaustive scan of ALL 16,384 hyperplanes w2_0 (1 on all k=9) on work_cr's exact Half 0!
hi_orig = _mask_eval(X, PRE_FI[0]) ^ (_mask_eval(X, PRE_FI[1]) & _mask_eval(X, PRE_FI[2]))
h0_k7 = [int(i) for i in idx7 if hi_orig[i] == 0]
print(f"\n1. work_cr PRE_FI Half 0 has {len(h0_k7)} k=7 rows + 12 k=9 rows.")
ns9 = gf2_nullspace(X[idx9])
def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v
p7_h0 = [pack_bits(_mask_eval(X[h0_k7], b)) for b in ns9]
v7 = (1 << len(h0_k7)) - 1
cur_m = 1
min_c = 999
hits_2T = []
for step in range(1, 1 << len(ns9)):
    bit = (step & -step).bit_length() - 1
    v7 ^= p7_h0[bit]
    cur_m ^= ns9[bit]
    c = v7.bit_count()
    if c < min_c: min_c = c
    if c <= 32:
        act7 = [h0_k7[i] for i in range(len(h0_k7)) if (v7 >> i) & 1]
        if is_affine_idx(list(idx9) + act7, [1]*12 + [0]*len(act7)):
            hits_2T.append((c, cur_m))
print(f"  min k7 surviving w2_0==1: {min_c}, 2-T Half 0 (affine leaf) hits: {len(hits_2T)}", hits_2T[:5])

# 2. Check ALL 1,125 A candidates for 1-T Half 0 (aux_i = 1 ^ (A & B)) AND 2-T Half 0 on unbalanced PRE_FI!
# First check: for a given k7_h0 size (say 50..90), how easily does a 2-T Half 0 exist?
# Wait: for Half 1 to fit in 4 T (2 leaves, each 1-AND -> 4 affine quarters), how many rows can Half 1 have?
# In work_cr, Half 1 had 51 k=8 + 78 k=7 = 129 rows -> 4 quarters of ~32 rows!
# What if Half 1 has 51 k=8 + 90 k=7 = 141 rows (quarters ~35 rows) or 51 + 100 = 151 rows (quarters ~38 rows)?
# Let's test! If k7_h0 = 80..95 -> Half 1 has 97..112 k=7 + 51 k=8 = 148..163 rows,
# AND in Half 0 (80..95 k=7 rows), min surviving w2_0==1 is ~22-28 rows -> AFFINE (2-T Half 0)!!
# WAIT A SECOND!! CHECK IF HALF 0 CAN BE 2-T EVEN WITH k7_h0 = 95..110 (so Half 1 only has ~135 rows!!)!
print("\n2. Searching balanced-ish PRE_FI (L0 ^ (A & B)) with 2-T Half 0 AND 4-T Half 1!")
# Build random 1-product witnesses separating k=9 (hi=0) from k=8 (hi=1) by solving L0 ^ (A & B)!
# Actually: easier! Any 1-product witness has EITHER:
#   (a) L0 ^ (A & B) where on k=8..9 (63 rows) it equals [k==8].
#   Look at how class_opt.one_product works! Let's just generate random 1-product witnesses separating k=9 from k=8!
from prefix import solve
X7 = X[idx7]; X8 = X[idx8]; X9 = X[idx9]
X63 = X[np.concatenate([idx8, idx9])]
y63 = np.concatenate([np.ones(len(idx8), dtype=np.int64), np.zeros(len(idx9), dtype=np.int64)])
X63_cols = [pack_bits(X63[:, c]) for c in range(26)]
p7_all = [pack_bits(_mask_eval(X7, b)) for b in ns9]

rng = random.Random(42)
# Generate random A (arbitrary 26-bit mask), try to solve L0 ^ (A & B) == y63 on X63!
# On rows where A==0: L0 == y63. On rows where A==1: L0 ^ B == y63!
# So BOTH X63[A==0] and X63[A==1] must have y63 affine-solvable!
found_2T = []
for trial in range(4000):
    mA = rng.getrandbits(26)
    eA = _mask_eval(X63, mA)
    r0 = np.where(eA == 0)[0]
    r1 = np.where(eA == 1)[0]
    if len(r0) > 36 or len(r1) > 36: continue
    c0_pk = [pack_bits(X63[r0, c]) for c in range(26)]
    L0 = solve(c0_pk, pack_bits(y63[r0]))
    if L0 is None: continue
    c1_pk = [pack_bits(X63[r1, c]) for c in range(26)]
    L1 = solve(c1_pk, pack_bits(y63[r1]))
    if L1 is None: continue
    mB = L0 ^ L1
    # Evaluate hi = L0 ^ (A & B) on X7!
    hi7 = _mask_eval(X7, L0) ^ (_mask_eval(X7, mA) & _mask_eval(X7, mB))
    n_h0_k7 = int((hi7 == 0).sum())
    n_h1_k7 = 192 - n_h0_k7
    if n_h1_k7 > 115:  # keep Half 1 <= 166 rows so 4-T Half 1 is easy!
        continue
    # Check ALL 16,384 w2_0 hyperplanes on this Half 0 for a 2-T Half 0!!
    h0_mask = pack_bits(1 - hi7)
    p7_m = [p & h0_mask for p in p7_all]
    v7 = h0_mask; cm = 1
    best_w2 = None
    for step in range(1, 1 << len(ns9)):
        bit = (step & -step).bit_length() - 1
        v7 ^= p7_m[bit]; cm ^= ns9[bit]
        c = v7.bit_count()
        if c <= 26:
            act7 = [int(idx7[i]) for i in range(192) if (v7 >> i) & 1]
            if is_affine_idx(list(idx9) + act7, [1]*12 + [0]*len(act7)):
                best_w2 = (c, cm)
                break
    if best_w2 is not None:
        found_2T.append((n_h1_k7, n_h0_k7, best_w2, (L0, mA, mB)))
        print(f"  HIT 2-T Half 0! trial={trial} k7_h1={n_h1_k7} (H1 total={n_h1_k7+51}) k7_h0={n_h0_k7} w2_surv={best_w2[0]} PRE_FI={(L0,mA,mB)}", flush=True)
        if len(found_2T) >= 15:
            break

print(f"\nFound {len(found_2T)} PRE_FI witnesses with 2-T Half 0! Testing 4-T Half 1 on best ones...", flush=True)
found_2T.sort()
for n_h1_k7, n_h0_k7, best_w2, fi_masks in found_2T[:8]:
    L0, mA, mB = fi_masks
    hi7 = _mask_eval(X7, L0) ^ (_mask_eval(X7, mA) & _mask_eval(X7, mB))
    h1_rows = [int(idx7[i]) for i in range(192) if hi7[i] == 1] + list(idx8)
    h1_y = [0] * n_h1_k7 + [1] * len(idx8)
    Xh1 = X[h1_rows]
    yh1 = np.array(h1_y, dtype=np.int64)
    # Try random w2_1 to split Half 1 into 2 quarters, and for each quarter find w3 making both sides affine!
    solved_h1 = None
    for t2 in range(400):
        w2 = rng.getrandbits(26)
        l2 = _mask_eval(Xh1, w2)
        q_w3 = []
        ok_both = True
        for qv in (0, 1):
            q_idx = [h1_rows[i] for i in range(len(h1_rows)) if l2[i] == qv]
            q_y = [h1_y[i] for i in range(len(h1_rows)) if l2[i] == qv]
            if len(q_idx) > 74:
                ok_both = False; break
            # Search w3 for this quarter (up to 600 trials)
            Xq = X[q_idx]
            w3_hit = None
            for t3 in range(600):
                w3 = rng.getrandbits(26)
                l3 = _mask_eval(Xq, w3)
                s0 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 0]
                if len(s0) > 36 or len(q_idx) - len(s0) > 36: continue
                y0 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 0]
                if not is_affine_idx(s0, y0): continue
                s1 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 1]
                y1 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 1]
                if is_affine_idx(s1, y1):
                    w3_hit = w3
                    break
            if w3_hit is None:
                ok_both = False; break
            q_w3.append(w3_hit)
        if ok_both:
            solved_h1 = (w2, q_w3[0], q_w3[1])
            break
    if solved_h1 is not None:
        print(f"  *** JACKPOT!! 2-T Half 0 + 4-T Half 1 (-1.00 T in FOLD_K!!) ***", flush=True)
        print(f"      PRE_FI = {fi_masks}", flush=True)
        print(f"      H0 w2_0 = {best_w2[1]} (surv k7={best_w2[0]})", flush=True)
        print(f"      H1 = {solved_h1}", flush=True)
        break
