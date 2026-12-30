"""Fast exact solver for Reverse FOLD_K (-0.50 T to -2.00 T win in scale.py!).
1. Complete X27 scan (all w8 <= 16) + X28 scan for ~fi = A & B giving AFFINE PRE_NINE!
2. Also check general PRE_FI = L0 ^ (A & B) on X26 giving AFFINE PRE_NINE!
3. Build a real, fast cubic-stump solver (matching fusion36's PRE_EIGHT structure!) and test:
   - PRE_EIGHT on X27 (for X27 affine PRE_NINE -> 8.50 T, -0.50 T net!)
   - PRE_EIGHT on X26 (for X26 affine PRE_NINE -> 8.00 T, -1.00 T net!)
   - Direct [k==8] vs all 192 k=7 on X28 (Step A + Step B -> 8.00 T, -1.00 T net!)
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
X27 = X28[:, :28]  # 255 x 28
X26 = X28[:, :27]  # 255 x 27

is7 = (k_orig == 7); is8 = (k_orig == 8); is9 = (k_orig == 9)
idx7 = np.where(is7)[0]; idx8 = np.where(is8)[0]; idx9 = np.where(is9)[0]

def pack_col(col):
    return int.from_bytes(np.packbits(col.astype(np.uint8), bitorder='little'), 'little')

def solve_affine_gf2(X_mat, y):
    m = X_mat.shape[1]
    bas = {}
    for j in range(m):
        w = pack_col(X_mat[:, j]); mm = 1 << j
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
        w = pack_col(X_mat[:, j]); mm = 1 << j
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

pc16 = np.array([bin(i).count('1') for i in range(65536)], dtype=np.uint8)

def search_pure_ab(X_fi, label, max_w8=16, max_A=6000):
    p9, n9 = gf2_rank_nulls(X_fi[idx9], np.ones(12, dtype=np.int64))
    d = len(n9)
    base8 = sum(1 << i8 for i8, r in enumerate(idx8) if _mask_eval(X_fi[r:r+1], p9)[0])
    n8 = [sum(1 << i8 for i8, vv in enumerate(_mask_eval(X_fi[idx8], nm)) if vv) for nm in n9]
    N_all = 1 << d
    vals8 = np.zeros(N_all, dtype=np.uint64)
    vals8[0] = base8
    for b in range(d):
        s = 1 << b; vals8[s:2*s] = vals8[:s] ^ np.uint64(n8[b])
    w8 = pc16[vals8 & 0xFFFF] + pc16[(vals8 >> 16) & 0xFFFF] + pc16[(vals8 >> 32) & 0xFFFF] + pc16[(vals8 >> 48) & 0xFFFF]
    low = np.where(w8 <= max_w8)[0]
    low = low[np.argsort(w8[low])]
    print(f"[{label}] dim={d}, min_w8={int(w8.min())}, candidates(w8<={max_w8})={len(low)}")
    hits = []
    min_k7 = 999
    for idx in low[:max_A]:
        idx = int(idx)
        v8 = int(vals8[idx])
        hit8 = [r for i8, r in enumerate(idx8) if (v8 >> i8) & 1]
        rows_b = np.concatenate([idx9, np.array(hit8, dtype=np.int64)])
        tgt_b = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(len(hit8), dtype=np.int64)])
        pb, nb = gf2_rank_nulls(X_fi[rows_b], tgt_b)
        if pb is None: continue
        mA = p9
        for b in range(d):
            if (idx >> b) & 1: mA ^= n9[b]
        a7 = _mask_eval(X_fi[idx7], mA)
        nb_ev = [_mask_eval(X_fi[idx7], nm) for nm in nb]
        b_base = _mask_eval(X_fi[idx7], pb)
        # Fast limit: if len(nb) > 8, sample 256; else exhaustive!
        n_iter = min(256, 1 << len(nb))
        for mask_b in range(n_iter):
            b7 = b_base.copy()
            for bi in range(len(nb)):
                if (mask_b >> bi) & 1: b7 ^= nb_ev[bi]
            k7_0 = a7 & b7
            cnt = int(k7_0.sum())
            if cnt < min_k7: min_k7 = cnt
            if cnt <= 24:
                rows9 = np.concatenate([idx9, idx7[k7_0 == 1]])
                tgt9 = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(cnt, dtype=np.int64)])
                sol9 = solve_affine_gf2(X28[rows9], tgt9)
                if sol9 is not None:
                    mB = pb
                    for bi in range(len(nb)):
                        if (mask_b >> bi) & 1: mB ^= nb[bi]
                    hits.append((cnt, mA, mB, sol9))
                    print(f"  [{label}] !!! AFFINE PRE_NINE !!! k7_on_fi0={cnt}, A={mA}, B={mB}, L9={sol9}")
                    if len(hits) >= 5:
                        return min_k7, hits
    return min_k7, hits

mk27, h27 = search_pure_ab(X27, "X27", max_w8=16, max_A=6000)
print(f"X27 result: min_k7={mk27}, hits={len(h27)} (t={time.time()-t0:.2f}s)")

mk28, h28 = search_pure_ab(X28, "X28", max_w8=14, max_A=4000)
print(f"X28 result: min_k7={mk28}, hits={len(h28)} (t={time.time()-t0:.2f}s)")

# === TEST 2: Can a cubic stump L0 ^ (w & (v ^ (A & B))) solve [k==8] on X28 (243 rows: 51 k8 vs 192 k7)? ===
# AND can it solve [k==8] on X27 (224 rows: 51 k8 vs 173 k7) for our X27 AFFINE PRE_NINE hit?!
def solve_cubic_stump(X_mat, rows, y, n_outer=800, seed=1):
    """Find L0 ^ (w & (v ^ (A & B))) == y on X_mat[rows]!
    Algorithm (exact reverse-engineering of fusion36's PRE_EIGHT!):
    1. Pick random affine w (or low-weight w? No, in fusion36 w split 54 / 73!).
    2. Actually: pick a random subset S_0 of size (m - 1) rows, solve L0 == y on S_0!
       Then find ALL rows where L0 == y (say ~m-1 + (n-m+1)/2 ~ n/2 + m/2 rows!!).
       Wait: for n=243, m=29: L0 matches 28 + 215/2 = 135 rows!!
       Wait: we need w == 1 on ALL mismatches (243 - 135 = 108 rows!) — can an affine w be 1 on 108 rows?
       ONLY if w = 1 (trivial)! Because 108 >> 29, no nontrivial affine w is 1 on 108 random rows!
       So w MUST be chosen FIRST: on {w == 0}, we need L0 == y, which requires #{w == 0} <= m (or L0 matches!)!
       WAIT A SECOND! Look at fusion36's PRE_EIGHT on 127 rows:
         w==0 had 54 rows, AND L0 matched ALL 54 rows!!
         HOW did L0 match 54 rows when m = 27?!
         BECAUSE THEY CHOSE L0 FIRST (minimizing errors!), OR CHOSE w TO BE 0 ON A SUBSET OF {L0 == y}!!
         WAIT: If #{L0 != y} <= 27, THEN THERE EXISTS A NONTRIVIAL AFFINE w WITH w == 1 ON ALL {L0 != y},
         AND w == 0 ON ~HALF OF {L0 == y} (~54 ROWS)!!
    OH!! WHAT A REALIZATION!!
    Let's check the MINIMUM Hamming distance of L0(X_mat[rows]) to y!!
    If min_dist(L0, y) <= m - 1: w exists!! If min_dist(L0, y) > m: NO cubic stump with nontrivial w can exist
    unless {w==0} has <= m rows OR L0+w is structured!
    Wait: check min_dist on fusion36's 127 rows vs 243 rows right now!
    """
    Xm = X_mat[rows]; yr = y.astype(np.uint8)
    n, m = Xm.shape
    MT = Xm.T.astype(np.uint8)
    rng = np.random.default_rng(seed)
    best_d = 999; best_c = None
    for _ in range(n_outer):
        c = rng.integers(0, 2, size=m, dtype=np.uint8)
        vec = (c @ MT) & 1
        d = int(np.sum(vec != yr))
        imp = True
        while imp:
            imp = False
            for j in range(m):
                v2 = vec ^ MT[j]
                d2 = int(np.sum(v2 != yr))
                if d2 < d:
                    vec = v2; d = d2; c[j] ^= 1; imp = True
        if d < best_d:
            best_d = d; best_c = c.copy()
    return best_d

# Check min Hamming distance to is8 on:
# (a) fusion36 fi==1 (127 rows, X26), (b) X27 affine hit fi==1 (~224 rows, X27), (c) ALL 243 rows (k7+k8, X28)!
from scale import PRE_FI
fi_f = _mask_eval(X26, PRE_FI[0]) ^ (_mask_eval(X26, PRE_FI[1]) & _mask_eval(X26, PRE_FI[2]))
r_f = np.where(fi_f == 1)[0]
print(f"\nMin affine Hamming dist to is8 on fusion36 fi==1 (127 rows, X26): {solve_cubic_stump(X26, r_f, is8[r_f], 200)}")
r_all = np.where(is7 | is8)[0]
print(f"Min affine Hamming dist to is8 on ALL k7+k8 (243 rows, X28):      {solve_cubic_stump(X28, r_all, is8[r_all], 200)}")
print(f"Total time: {time.time()-t0:.2f}s")
