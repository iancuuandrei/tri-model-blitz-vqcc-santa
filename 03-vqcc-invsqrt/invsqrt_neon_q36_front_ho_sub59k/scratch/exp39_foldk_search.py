"""Search for cheaper FOLD_K reverse decoder (currently 12.00 T = aux_i(1) + e(2) + e1(1) + H0(3) + H1(4) + x4(1))!
Test:
1. Unbalanced 1-product aux_i = 1 ^ (A & B) where A=B=1 on all 12 k=9 rows, A&B=0 on all 51 k=8 rows,
   minimizing # of k=7 rows in Half 0 (aux_i == 0)!
   - If k7_h0 <= 13 -> Half 0 is AFFINE (1 T instead of 3 T -> -2.0 T on H0!)
   - If k7_h0 <= 35 -> Half 0 has 1-AND (2 T instead of 3 T -> -1.0 T on H0!)
   AND simultaneously check if Half 1 (k=8 vs remaining k=7) still fits in 4 T (or 3 T with zero leaf)!
2. Check if ANY linear form separates k=9 (12 rows) from k=8 (51 rows)!
3. Check if ANY linear form is 0 on all 51 k=8 rows (zero leaf for Half 1!)!
"""
import sys, random
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from rare import cols
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)  # 255 x 26

idx7 = np.where(k_orig == 7)[0]
idx8 = np.where(k_orig == 8)[0]
idx9 = np.where(k_orig == 9)[0]
print(f"Row counts: k=7: {len(idx7)}, k=8: {len(idx8)}, k=9: {len(idx9)}, cols: {X.shape[1]}")

def gf2_nullspace(M):
    """Return basis of {w : M @ w == 0 mod 2} as list of int bitmasks."""
    rows = [sum(int(M[r, c]) << c for c in range(M.shape[1])) for r in range(M.shape[0])]
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    # Back-substitute
    for p in sorted(pivs.keys()):
        for q in list(pivs.keys()):
            if q > p and ((pivs[q] >> p) & 1):
                pivs[q] ^= pivs[p]
    free = [c for c in range(M.shape[1]) if c not in pivs]
    basis = []
    for f in free:
        vec = 1 << f
        for p, rw in pivs.items():
            if (rw >> f) & 1:
                vec |= 1 << p
        basis.append(vec)
    return basis

def gf2_rank(M):
    rows = [sum(int(M[r, c]) << c for c in range(M.shape[1])) for r in range(M.shape[0])]
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs)

def mask_eval(M, mask):
    out = np.zeros(M.shape[0], dtype=np.int64)
    for c in range(M.shape[1]):
        if (mask >> c) & 1:
            out ^= M[:, c]
    return out

def is_affine_solvable(M, y):
    # Check if y is in column space of M over GF(2)
    # Equivalently rank([M | y]) == rank(M)
    My = np.column_stack([M, y])
    return gf2_rank(My) == gf2_rank(M)

# 1. Check linear separation of k=9 from k=8!
X89 = X[np.concatenate([idx8, idx9])]
y89 = np.concatenate([np.zeros(len(idx8), dtype=np.int64), np.ones(len(idx9), dtype=np.int64)])
print("Linear separator between k=8 and k=9 exists?", is_affine_solvable(X89, y89))

# 2. Check basis of hyperplanes that are 0 on all 12 k=9 rows (or 1 on all 12 k=9 rows)!
# Note: X[:, 0] is constant 1, so w is 1 on all k=9 iff (w^1) is 0 on all k=9!
ns9 = gf2_nullspace(X[idx9])
print(f"Nullspace dim of k=9 (12 rows): {len(ns9)} (expect 14)")

# Check ALL 2^14 = 16,384 hyperplanes that are 1 on all k=9 rows!
# For each such hyperplane A (A = 1 ^ comb(ns9)):
#   count how many k=8 rows have A==1 (need few so B can kill them!) and how many k=7 rows have A==1!
X7 = X[idx7]; X8 = X[idx8]; X9 = X[idx9]
# Precompute basis evaluations on X7 and X8
ns9_e7 = [mask_eval(X7, b) for b in ns9]
ns9_e8 = [mask_eval(X8, b) for b in ns9]
# Pack as python big ints (192 bits for X7, 51 bits for X8) for ultra-fast Gray-code scan!
def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v
p7 = [pack_bits(e) for e in ns9_e7]
p8 = [pack_bits(e) for e in ns9_e8]
all7 = (1 << len(idx7)) - 1
all8 = (1 << len(idx8)) - 1

cands_A = []
v7, v8, cur_m = all7, all8, 1  # start with A = 1 (all 1s on k=9, k=8, k=7)
for step in range(1, 1 << len(ns9)):
    bit = (step & -step).bit_length() - 1
    v7 ^= p7[bit]
    v8 ^= p8[bit]
    cur_m ^= ns9[bit]
    c8 = v8.bit_count()
    c7 = v7.bit_count()
    if c8 <= 16:
        cands_A.append((c8, c7, cur_m, v7, v8))
cands_A.sort()
print(f"Hyperplanes A==1 on all k=9 with <=16 hits on k=8: {len(cands_A)}")
for c8, c7, mA, v7, v8 in cands_A[:10]:
    print(f"  A: k8_hits={c8:2d}, k7_hits={c7:3d}, mask={mA}")

# For top A candidates, find ALL B (1 on all k=9, 0 on all k=8 hits of A) and find MINIMUM k7 hits of (A & B)!!
best_h0 = (999, None)
best_valid_pairs = []
for c8, c7, mA, v7_A, v8_A in cands_A[:80]:
    # Rows of k=8 where A==1:
    hit8 = [idx8[i] for i in range(len(idx8)) if (v8_A >> i) & 1]
    # B must satisfy: B==1 on idx9, B==0 on hit8!
    # i.e. B = 1 ^ u where u==0 on idx9, u==1 on hit8!
    M_cons = X[np.concatenate([idx9, hit8])] if hit8 else X[idx9]
    y_cons = np.concatenate([np.ones(len(idx9), dtype=np.int64), np.zeros(len(hit8), dtype=np.int64)]) if hit8 else np.ones(len(idx9), dtype=np.int64)
    if not is_affine_solvable(M_cons, y_cons):
        continue
    # Find one particular solution B0 and nullspace of M_cons!
    cols_pk = [pack_bits(M_cons[:, c]) for c in range(26)]
    B0 = solve(cols_pk, pack_bits(y_cons))
    if B0 is None: continue
    nsB = gf2_nullspace(M_cons)
    # Evaluate B0 and nsB on X7 masked by v7_A!
    e7_B0 = pack_bits(mask_eval(X7, B0)) & v7_A
    p7_nsB = [pack_bits(mask_eval(X7, b)) & v7_A for b in nsB]
    # Scan all 2^len(nsB) (or up to 2^12)
    lim = 1 << min(len(nsB), 13)
    cur7 = e7_B0; curB = B0
    for st in range(lim):
        if st > 0:
            bit = (st & -st).bit_length() - 1
            cur7 ^= p7_nsB[bit]
            curB ^= nsB[bit]
        cnt7 = cur7.bit_count()
        if cnt7 < best_h0[0]:
            best_h0 = (cnt7, (mA, curB, c8, c7, len(nsB)))
        if cnt7 <= 22:
            # Check if Half 0 (k=9 vs these cnt7 rows of k=7) is AFFINE (0 ANDs -> 1 T Half 0!!)!
            h7_rows = [idx7[i] for i in range(len(idx7)) if (cur7 >> i) & 1]
            Mh0 = X[np.concatenate([idx9, h7_rows])]
            yh0 = np.concatenate([np.ones(len(idx9), dtype=np.int64), np.zeros(len(h7_rows), dtype=np.int64)])
            aff_ok = is_affine_solvable(Mh0, yh0)
            best_valid_pairs.append((cnt7, aff_ok, mA, curB, cur7))

print(f"\nBEST Half 0 (aux_i = 1 ^ (A & B)): min k7_h0 = {best_h0[0]}, info = {best_h0[1]}")
aff_hits = [p for p in best_valid_pairs if p[1]]
print(f"Total pairs with AFFINE Half 0 (1 T instead of 3 T -> -2.0 T on H0!!): {len(aff_hits)}")
if aff_hits:
    aff_hits.sort(key=lambda t: t[0])
    print("  Top 5 AFFINE Half 0 pairs (k7_h0, mA, mB):", [(t[0], t[2], t[3]) for t in aff_hits[:5]])
    # NOW TEST IF HALF 1 (aux_i == 1, i.e., remaining ~180 k=7 + 51 k=8) HAS A 4-T SPLIT TREE!
    # Wait: Half 1 has 230+ rows (51 k=8 + ~180 k=7). Can a 2-level split tree (4 quarters = 4 T) solve Half 1?!
    # Let's test 2000 random w2_1 hyperplanes on Half 1 for the top AFFINE Half 0 pair!
    for cnt7, _, mA, mB, cur7 in aff_hits[:3]:
        rem7 = [idx7[i] for i in range(len(idx7)) if not ((cur7 >> i) & 1)]
        Xh1 = X[np.concatenate([rem7, idx8])]
        yh1 = np.concatenate([np.zeros(len(rem7), dtype=np.int64), np.ones(len(idx8), dtype=np.int64)])
        print(f"\n  Testing Half 1 ({len(rem7)} k=7 + {len(idx8)} k=8 = {len(yh1)} rows) for 1-AND quarters:")
        # Check if 1-AND (2 affine halves) works on random 50/50 subsets of size ~115!
        # Wait: 115 rows split into 2 halves of ~57 rows -> each half has 57 rows in 26 vars!
        # For an affine function to fit 57 rows in 26 vars, we need a hyperplane w3 that puts ALL k=8 on one side
        # OR puts <=25 rows in each leaf!
        # Wait: how did work_cr's PRE_SPLIT_TREE solve Half 1?! Let's check work_cr's Half 1 row counts!!
        break

from scale import PRE_FI, PRE_SPLIT_TREE, _mask_eval
hi_orig = _mask_eval(X, PRE_FI[0]) ^ (_mask_eval(X, PRE_FI[1]) & _mask_eval(X, PRE_FI[2]))
print("\nFor comparison, work_cr PRE_FI split:")
print(f"  Half 0: total={int((hi_orig==0).sum())}, k=9={int(((hi_orig==0)&(k_orig==9)).sum())}, k=7={int(((hi_orig==0)&(k_orig==7)).sum())}")
print(f"  Half 1: total={int((hi_orig==1).sum())}, k=8={int(((hi_orig==1)&(k_orig==8)).sum())}, k=7={int(((hi_orig==1)&(k_orig==7)).sum())}")
w2_1, w3_10, w3_11 = PRE_SPLIT_TREE[1]
Xh1_o = X[hi_orig == 1]; yh1_o = (k_orig[hi_orig == 1] == 8).astype(int)
l2 = _mask_eval(Xh1_o, w2_1)
for qv, w3 in [(0, w3_10), (1, w3_11)]:
    Xq = Xh1_o[l2 == qv]; yq = yh1_o[l2 == qv]
    l3 = _mask_eval(Xq, w3)
    print(f"  work_cr H1 q={qv}: total={len(yq)} (ones={yq.sum()}) -> l3=0: {int((l3==0).sum())} (ones={int(yq[l3==0].sum())}), l3=1: {int((l3==1).sum())} (ones={int(yq[l3==1].sum())})")
