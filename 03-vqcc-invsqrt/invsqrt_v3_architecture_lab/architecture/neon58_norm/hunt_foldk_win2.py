"""Direct 4-second search for -1.00 T or -2.00 T in Reverse FOLD_K (scale.py):
  Test A: ~fi = A & B on X27 (joint+c2+c3) -> find AFFINE PRE_NINE (on X28)!
  Test B: General PRE_FI = L0 ^ (A & B) on X26 -> minimize k7_on_fi1 (target <= 50!) AND check RANK-1 PRE_EIGHT on X26/X27!
  Test C: Directly check if PRE_EIGHT on X26 or X27 can be RANK-1 L0 ^ (A & B) when k7_on_fi1 <= 55!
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

# === TEST A: Exhaustive ~fi = A & B on X27 (2^16 = 65536) for AFFINE PRE_NINE! ===
p9_27, n9_27 = gf2_rank_nulls(X27[idx9], np.ones(12, dtype=np.int64))
d27 = len(n9_27)
base8 = 0
for i8, r in enumerate(idx8):
    if _mask_eval(X27[r:r+1], p9_27)[0]: base8 |= (1 << i8)
n8_bits = []
for nm in n9_27:
    vv = 0; ev = _mask_eval(X27[idx8], nm)
    for i8 in range(51):
        if ev[i8]: vv |= (1 << i8)
    n8_bits.append(vv)

N_all = 1 << d27
vals8 = np.zeros(N_all, dtype=np.uint64)
vals8[0] = base8
for b in range(d27):
    step = 1 << b
    vals8[step:2*step] = vals8[:step] ^ np.uint64(n8_bits[b])

# popcount fast via table
pc16 = np.array([bin(i).count('1') for i in range(65536)], dtype=np.uint8)
w8_arr = (pc16[vals8 & 0xFFFF] + pc16[(vals8 >> 16) & 0xFFFF] + pc16[(vals8 >> 32) & 0xFFFF] + pc16[(vals8 >> 48) & 0xFFFF])
print(f"TEST A (X27): min w8 = {int(w8_arr.min())}, count(w8<=15) = {int((w8_arr<=15).sum())}")

low_idx = np.where(w8_arr <= 14)[0]
low_idx = low_idx[np.argsort(w8_arr[low_idx])]
aff_hits = []
min_k7 = 999
for idx in low_idx[:1500]:
    idx = int(idx)
    v8 = int(vals8[idx])
    hit8 = [r for i8, r in enumerate(idx8) if (v8 >> i8) & 1]
    rows_b = np.concatenate([idx9, np.array(hit8, dtype=np.int64)])
    tgt_b = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(len(hit8), dtype=np.int64)])
    pb, nb = gf2_rank_nulls(X27[rows_b], tgt_b)
    if pb is None: continue
    mA = p9_27
    for b in range(d27):
        if (idx >> b) & 1: mA ^= n9_27[b]
    a7 = _mask_eval(X27[idx7], mA)
    nb_ev = [_mask_eval(X27[idx7], nm) for nm in nb]
    b_base = _mask_eval(X27[idx7], pb)
    for mask_b in range(1 << len(nb)):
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
                aff_hits.append((cnt, mA, mB, sol9))
                print(f"  !!! X27 AFFINE PRE_NINE !!! k7_on_fi0={cnt}, A={mA}, B={mB}, L_nine={sol9}")
                break
    if len(aff_hits) >= 10: break
print(f"TEST A done in {time.time()-t0:.2f}s: min_k7={min_k7}, aff_hits={len(aff_hits)}")

# === TEST B: Check if PRE_EIGHT on X26 or X27 can be RANK-1 L0 ^ (A & B) for ANY PRE_FI = L0 ^ (A & B) on X26! ===
# Wait: FIRST test on X26 how small k7_on_fi1 can get for PRE_FI = L0 ^ (A & B) (with fi=0 on k=9, fi=1 on k=8)!
# How: pick L0_fi (affine on X26) with L0_fi == 0 on k=9 (dim 15) and L0_fi == 1 on AS MANY k=8 rows as possible
# AND L0_fi == 0 on AS MANY k=7 rows as possible!!
# Wait: we ALREADY computed vals8 for all 2^15 A(X26)==1 on k=9! Complementing gives L0_fi == 0 on k=9!
# If A == 1 on k=9 and w8(A) <= 15 (so A==0 on >= 36 of 51 k=8 rows!):
# Let L0_fi = 1 ^ A! Then L0_fi == 0 on k=9, AND L0_fi == 1 on >= 36 of 51 k=8 rows (missing only w8 <= 15 k=8 rows)!
# Now we want fi = L0_fi ^ (P & Q) == 0 on k=9 and 1 on k=8 ->
#   P & Q MUST be 0 on k=9 (12 rows) AND 0 on the (51 - w8) k=8 rows where L0_fi == 1,
#   AND P & Q MUST be 1 on the w8 (<= 15!) k=8 rows where L0_fi == 0!!
# WAIT A SECOND!! CHECK THAT!!
# If L0_fi = 1 ^ A (where A==1 on k=9, A==1 on w8 <= 14 k=8 rows, AND A==1 on LARGE number of k=7 rows -> L0_fi==0 on LARGE number of k=7 rows!):
# Then on k=7, fi == 1 ONLY when (A == 0) OR (A == 1 AND P & Q == 1) -> that's (~A) | (P & Q)!
# So we want A to have MAXIMUM weight on k=7 (so ~A has MINIMUM weight on k=7!) AND w8 <= 14 on k=8!
print(f"\n=== TEST B: Minimizing k7_on_fi1 via PRE_FI = (1^A) ^ (P & Q) on X26 ===")
p9_26, n9_26 = gf2_rank_nulls(X26[idx9], np.ones(12, dtype=np.int64))
d26 = len(n9_26)
base8_26 = 0
for i8, r in enumerate(idx8):
    if _mask_eval(X26[r:r+1], p9_26)[0]: base8_26 |= (1 << i8)
n8_26 = [sum(1 << i8 for i8, v in enumerate(_mask_eval(X26[idx8], nm)) if v) for nm in n9_26]
v8_26 = np.zeros(1 << d26, dtype=np.uint64)
v8_26[0] = base8_26
for b in range(d26):
    s = 1 << b; v8_26[s:2*s] = v8_26[:s] ^ np.uint64(n8_26[b])
w8_26 = pc16[v8_26 & 0xFFFF] + pc16[(v8_26 >> 16) & 0xFFFF] + pc16[(v8_26 >> 32) & 0xFFFF] + pc16[(v8_26 >> 48) & 0xFFFF]

# Also compute weight on k=7 for ALL 2^15 A's in 0.05s (3 uint64 chunks)!
v7_0 = np.zeros(1 << d26, dtype=np.uint64)
v7_1 = np.zeros(1 << d26, dtype=np.uint64)
v7_2 = np.zeros(1 << d26, dtype=np.uint64)
def pack3(ev):
    a = sum(1 << i for i in range(64) if ev[i])
    b = sum(1 << i for i in range(64) if ev[64+i])
    c = sum(1 << i for i in range(64) if ev[128+i])
    return a, b, c
a0, b0, c0 = pack3(_mask_eval(X26[idx7], p9_26))
v7_0[0], v7_1[0], v7_2[0] = a0, b0, c0
for bit in range(d26):
    na, nb, nc = pack3(_mask_eval(X26[idx7], n9_26[bit]))
    s = 1 << bit
    v7_0[s:2*s] = v7_0[:s] ^ np.uint64(na)
    v7_1[s:2*s] = v7_1[:s] ^ np.uint64(nb)
    v7_2[s:2*s] = v7_2[:s] ^ np.uint64(nc)
def pop64(arr):
    return (pc16[arr & 0xFFFF].astype(np.int32) + pc16[(arr >> 16) & 0xFFFF] +
            pc16[(arr >> 32) & 0xFFFF] + pc16[(arr >> 48) & 0xFFFF])
w7_26 = pop64(v7_0) + pop64(v7_1) + pop64(v7_2)

# Find A with w8 <= 15 AND MAXIMUM w7 (minimum 192 - w7)!
cand = np.where(w8_26 <= 15)[0]
best_c = cand[np.argsort(-(w7_26[cand]))][:10]
for ci in best_c[:5]:
    print(f"  A idx={ci}: w8={w8_26[ci]}, w7={w7_26[ci]} -> (~A) has ONLY {192 - w7_26[ci]} k=7 hits!")

# WAIT A SECOND!! CHECK IF ANY PRE_FI (with L0 = 1^A) HAS A RANK-1 PRE_EIGHT ON X26 OR X27!
# Wait: for fi = (1^A) ^ (P & Q) where P & Q == 1 on the w8 rows of is8 where A==1, and 0 on k=9 and on (is8 where A==0):
# Notice P & Q is 1 on <= 15 k=8 rows, so P==1, Q==1 on those <= 15 rows, and P & Q == 0 on 12 + (51-w8) rows!
# Actually, let's check BOTH:
#   (i) On our best ~A (only ~60 k=7 hits!), can we get PRE_FI = (1^A) ^ (P & Q) with k7_on_fi1 <= 75?
#   (ii) On ANY subset of k=7 of size K7 (say K7 = 45, 55, 65), can PRE_EIGHT on X27 be RANK-1 L0 ^ (A & B)?!
#   Wait: let's directly test whether PRE_EIGHT on X27 can be RANK-1 on `is8` (51 rows) + `is7 & (~A)` (where ~A has only 192-w7 rows)!!
#   How to test if y = is8 is RANK-1 L0 ^ (P & Q) on rows R (size ~110) in X27 (28 cols)?!
#   We need L0 such that e = y ^ L0 = P & Q -> i.e. #{e == 1} <= 25 (or #{e == 0} <= 25)!!
#   Let's check the MINIMUM Hamming distance of ANY affine L0(X27) to `y = is8` on R = idx8 U {idx7 : ~A==1}!!
ci0 = int(best_c[0])
mA0 = p9_26
for b in range(d26):
    if (ci0 >> b) & 1: mA0 ^= n9_26[b]
a7_0 = _mask_eval(X26[idx7], mA0)
R_test = np.concatenate([idx8, idx7[a7_0 == 0]])
y_test = np.concatenate([np.ones(51, dtype=np.uint8), np.zeros(len(R_test) - 51, dtype=np.uint8)])
# Greedy coordinate descent over 28 bits of L0 on X27[R_test] to minimize min(ham(L0, y), ham(1^L0, y))!
rng = np.random.default_rng(7)
M_R = X27[R_test].T.astype(np.uint8)  # 28 x |R|
best_d = 999
for tr in range(500):
    c = rng.integers(0, 2, size=28, dtype=np.uint8)
    vec = (c @ M_R) & 1
    d = int(np.sum(vec != y_test))
    d = min(d, len(y_test) - d)
    imp = True
    while imp:
        imp = False
        for j in range(28):
            v2 = vec ^ M_R[j]
            d2 = int(np.sum(v2 != y_test))
            d2 = min(d2, len(y_test) - d2)
            if d2 < d:
                vec = v2; d = d2; imp = True
    if d < best_d: best_d = d
print(f"On best ~A subset ({len(R_test)} rows: 51 k8 + {len(R_test)-51} k7), min affine Hamming dist to is8 on X27: {best_d}!")
print(f"Total time: {time.time()-t0:.2f}s")
