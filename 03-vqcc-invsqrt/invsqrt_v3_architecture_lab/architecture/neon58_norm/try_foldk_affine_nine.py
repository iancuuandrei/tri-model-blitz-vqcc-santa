"""2-second test: Pick low-weight affine L_nine(X28) (==1 on 12 k=9 rows, ==1 on <= 62 k=7 rows),
and search for rank-1 PRE_FI = L0 ^ (A & B) on X26 that separates:
  fi == 0 on k=9 (12 rows)
  fi == 1 on k=8 (51 rows) U {k=7 : L_nine == 1} (~60 rows) = ~111 rows!
  fi FREE on {k=7 : L_nine == 0} (~132 rows)!
AND check how many k=7 rows land in fi==1 (for PRE_EIGHT)!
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
lc = low_carries(pre25)
X28 = np.column_stack([np.ones(255, dtype=np.int64)] + pre25 + lc)
X26 = X28[:, :27]

is7 = (k_orig == 7); is8 = (k_orig == 8); is9 = (k_orig == 9)
idx7 = np.where(is7)[0]; idx8 = np.where(is8)[0]; idx9 = np.where(is9)[0]

def pack_col(col):
    return int.from_bytes(np.packbits(col.astype(np.uint8), bitorder='little'), 'little')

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

# Precompute ALL 2^15 A(X26) == 1 on k=9 (12 rows) with their bitmasks on k=8 (51 bits) and k=7 (192 bits)!
p9_26, n9_26 = gf2_rank_nulls(X26[idx9], np.ones(12, dtype=np.int64))
d26 = len(n9_26)
N_all = 1 << d26
pc16 = np.array([bin(i).count('1') for i in range(65536)], dtype=np.uint8)
def pop64(arr):
    return (pc16[arr & 0xFFFF].astype(np.int32) + pc16[(arr >> 16) & 0xFFFF] +
            pc16[(arr >> 32) & 0xFFFF] + pc16[(arr >> 48) & 0xFFFF])

def enum_eval(X_sub, p_mask, n_masks):
    """Evaluate all 2^d forms on X_sub (M rows) into list of uint64 arrays (64 rows each)."""
    M = X_sub.shape[0]; d = len(n_masks); K = (M + 63) // 64
    out = [np.zeros(1 << d, dtype=np.uint64) for _ in range(K)]
    ev0 = _mask_eval(X_sub, p_mask)
    for c in range(K):
        out[c][0] = sum(1 << i for i in range(min(64, M - 64*c)) if ev0[64*c + i])
    for bit in range(d):
        ev = _mask_eval(X_sub, n_masks[bit])
        s = 1 << bit
        for c in range(K):
            w = sum(1 << i for i in range(min(64, M - 64*c)) if ev[64*c + i])
            out[c][s:2*s] = out[c][:s] ^ np.uint64(w)
    return out

e8 = enum_eval(X26[idx8], p9_26, n9_26)[0]   # 51 bits
e7 = enum_eval(X26[idx7], p9_26, n9_26)      # 3 x 64 = 192 bits

# Find 20 diverse low-weight affine L_nine(X28) == 1 on k=9!
p9_28, n9_28 = gf2_rank_nulls(X28[idx9], np.ones(12, dtype=np.int64))
M_part = _mask_eval(X28[idx7], p9_28)
M_null = np.array([_mask_eval(X28[idx7], nm) for nm in n9_28], dtype=np.uint8)
d28 = len(n9_28)
rng = np.random.default_rng(123)
lnines = {}
for tr in range(400):
    c = rng.integers(0, 2, size=d28, dtype=np.uint8)
    vec = M_part.copy()
    for i in range(d28):
        if c[i]: vec ^= M_null[i]
    w = int(vec.sum())
    imp = True
    while imp:
        imp = False
        for i in range(d28):
            w2 = int((vec ^ M_null[i]).sum())
            if w2 < w: vec ^= M_null[i]; c[i] ^= 1; w = w2; imp = True
    if w <= 68:
        mm = p9_28
        for i in range(d28):
            if c[i]: mm ^= n9_28[i]
        lnines[mm] = (w, vec.copy())

print(f"Found {len(lnines)} distinct L_nine(X28) with w7 <= 68 (min={min(v[0] for v in lnines.values())}) in {time.time()-t0:.2f}s")

# For EACH L_nine, test if ~fi = A & B (on X26) can vanish on ALL k=8 (51) U {k=7 : L_nine==1} (~60)!
# Notice: A & B == 0 on S1 = k8 U bad_k7 iff B == 0 on {x in S1 : A(x) == 1}!
# Since X26 has 27 cols and k=9 takes 12 rows, B exists almost surely if |{x in S1 : A(x)==1}| <= 15!!
# Check min |{x in S1 : A(x)==1}| over ALL 2^15 A's in 0.01s per L_nine!!
best_overall = (999, None)
for mm, (w7, vec7) in sorted(lnines.items(), key=lambda kv: kv[1][0])[:30]:
    # Pack vec7 (bad_k7) into 3 uint64 masks
    m0 = np.uint64(sum(1 << i for i in range(64) if vec7[i]))
    m1 = np.uint64(sum(1 << i for i in range(64) if vec7[64+i]))
    m2 = np.uint64(sum(1 << i for i in range(64) if vec7[128+i]))
    tot_hits = pop64(e8) + pop64(e7[0] & m0) + pop64(e7[1] & m1) + pop64(e7[2] & m2)
    mn = int(tot_hits.min())
    if mn < best_overall[0]:
        best_overall = (mn, mm, w7, int(np.argmin(tot_hits)))
    if mn <= 16:
        idx = int(np.argmin(tot_hits))
        print(f"  !!! CANDIDATE !!! L_nine={mm} (w7={w7}), A_idx={idx}, hits_on_S1={mn}!!")
        # Check exact B!
        mA = p9_26
        for b in range(d26):
            if (idx >> b) & 1: mA ^= n9_26[b]
        a_all = _mask_eval(X26, mA)
        s1_rows = np.concatenate([idx8, idx7[vec7 == 1]])
        hit_rows = s1_rows[a_all[s1_rows] == 1]
        rows_b = np.concatenate([idx9, hit_rows])
        tgt_b = np.concatenate([np.ones(12, dtype=np.int64), np.zeros(len(hit_rows), dtype=np.int64)])
        pb, nb = gf2_rank_nulls(X26[rows_b], tgt_b)
        if pb is not None:
            print(f"    *** EXACT PRE_FI + AFFINE PRE_NINE FOUND ON X26!! A={mA}, B={pb}, L_nine={mm}, dim(nb)={len(nb)} ***")
            b_all = _mask_eval(X26, pb)
            fi_v = 1 ^ (a_all & b_all)
            print(f"    k7_on_fi0={int((fi_v[idx7]==0).sum())}, k7_on_fi1={int((fi_v[idx7]==1).sum())}")

print(f"Best min hits on S1 (k8 U bad_k7) across 30 L_nines: {best_overall[:3]} (t={time.time()-t0:.2f}s)")
