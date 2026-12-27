"""Test TWO critical breakthroughs in parallel:
1. Proper `class_opt.one_product` search for FOLD_K PRE_FI giving a 2-T Half 0 (-1.00 T) + 4-T Half 1!
   (And check if 1-T Half 0 or 3-T Half 1 is possible!)
2. Check if A >= 1 extra |0> ancilla wires drops L=6 zero-supported shift from M=7 to M=6!
"""
import sys, random, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from rare import cols
from prefix import compact, solve
from scale import _mask_eval

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)  # 255 x 26

idx7 = np.where(k_orig == 7)[0]
idx8 = np.where(k_orig == 8)[0]
idx9 = np.where(k_orig == 9)[0]
X7 = X[idx7]; X8 = X[idx8]; X9 = X[idx9]

def pack_rows(M):
    return [sum(int(M[r, c]) << c for c in range(M.shape[1])) for r in range(M.shape[0])]
def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v
def gf2_nullspace(M):
    rows = pack_rows(M)
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs: pivs[p] = rw; break
            rw ^= pivs[p]
    for p in sorted(pivs.keys()):
        for q in list(pivs.keys()):
            if q > p and ((pivs[q] >> p) & 1): pivs[q] ^= pivs[p]
    free = [c for c in range(M.shape[1]) if c not in pivs]
    basis = []
    for f in free:
        vec = 1 << f
        for p, rw in pivs.items():
            if (rw >> f) & 1: vec |= 1 << p
        basis.append(vec)
    return basis

X_rows = pack_rows(X)
def is_affine_idx(row_idxs, y_vals):
    pivs = {}
    for idx, yv in zip(row_idxs, y_vals):
        rw = X_rows[idx]
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs: pivs[p] = (rw, yv); break
            pr, py = pivs[p]
            rw ^= pr; yv ^= py
        else:
            if yv: return False
    return True

# Use compact() on x=1..63 (k in {8, 9}) just like class_opt.one_product!!
# Note: in adjust_pre_div2, k_orig[:63] has k=8 (51 rows) and k=9 (12 rows)!
pre63 = [w[:63] for w in pre]
tgt63 = (k_orig[:63] != 9).astype(int)
xx, z, one = compact(pre63, tgt63)
n = len(xx)
ns9 = gf2_nullspace(X9)
p7_all = [pack_bits(_mask_eval(X7, b)) for b in ns9]

rng = random.Random(12345)
found_fi = []
t0 = time.time()
for trial in range(120000):
    w = rng.getrandbits(n)
    if not w: continue
    L = 0
    for i, val in enumerate(xx):
        if (w >> i) & 1: L ^= val
    cL = (L & one).bit_count()
    if cL < 18 or (63 - cL) < 18: continue
    b0 = solve([one ^ L] + [val & (one ^ L) for val in xx], z & (one ^ L))
    if b0 is None: continue
    b1 = solve([L] + [val & L for val in xx], z & L)
    if b1 is None: continue
    # Found valid 1-product witness: L0 = b0, A = w << 1, B = b0 ^ b1!
    mL0 = b0
    mA = w << 1
    mB = b0 ^ b1
    # Verify on X[:63]
    hi63 = _mask_eval(X[:63], mL0) ^ (_mask_eval(X[:63], mA) & _mask_eval(X[:63], mB))
    assert np.array_equal(hi63, tgt63)
    # Check k=7 split!
    hi7 = _mask_eval(X7, mL0) ^ (_mask_eval(X7, mA) & _mask_eval(X7, mB))
    n_h0_k7 = int((hi7 == 0).sum())
    n_h1_k7 = 192 - n_h0_k7
    found_fi.append((n_h0_k7, n_h1_k7, (mL0, mA, mB), hi7))
    if len(found_fi) % 50 == 0:
        print(f"  found {len(found_fi)} PRE_FI witnesses in {trial+1} trials ({time.time()-t0:.1f}s); min k7_h0={min(f[0] for f in found_fi)}", flush=True)
    if len(found_fi) >= 250:
        break

print(f"\nTotal PRE_FI witnesses found: {len(found_fi)} ({time.time()-t0:.1f}s)")
found_fi.sort(key=lambda f: f[0])
print("Smallest k7_h0 counts:", [f[0] for f in found_fi[:20]])

# Now test ALL found PRE_FI with k7_h0 <= 105 (so Half 1 has <= 138 rows -> 4-T Half 1 feasible!)
# for a 2-T Half 0 (scanning ALL 16,384 w2_0 hyperplanes!)!
hits_2T = []
for n_h0_k7, n_h1_k7, fi_masks, hi7 in found_fi:
    if n_h0_k7 > 110: continue
    h0_mask = pack_bits(1 - hi7)
    p7_m = [p & h0_mask for p in p7_all]
    v7 = h0_mask; cm = 1
    best_c = 999; best_w2 = None
    for step in range(1, 1 << len(ns9)):
        bit = (step & -step).bit_length() - 1
        v7 ^= p7_m[bit]; cm ^= ns9[bit]
        c = v7.bit_count()
        if c < best_c: best_c = c
        if c <= 26:
            act7 = [int(idx7[i]) for i in range(192) if (v7 >> i) & 1]
            if is_affine_idx(list(idx9) + act7, [1]*12 + [0]*len(act7)):
                best_w2 = (c, cm)
                break
    if best_w2 is not None:
        hits_2T.append((n_h1_k7, n_h0_k7, best_w2, fi_masks, hi7))
        print(f"  *** 2-T Half 0 HIT! k7_h0={n_h0_k7}, k7_h1={n_h1_k7} (H1_tot={n_h1_k7+51}), w2_surv={best_w2[0]}, PRE_FI={fi_masks} ***", flush=True)

print(f"\nTotal 2-T Half 0 hits: {len(hits_2T)}")
hits_2T.sort()  # smallest H1_tot first!
for n_h1_k7, n_h0_k7, best_w2, fi_masks, hi7 in hits_2T[:10]:
    h1_rows = [int(idx7[i]) for i in range(192) if hi7[i] == 1] + list(idx8)
    h1_y = [0] * n_h1_k7 + [1] * len(idx8)
    Xh1 = X[h1_rows]
    # Search for 4-T Half 1!
    print(f"  Solving 4-T Half 1 (total={len(h1_rows)}, k7={n_h1_k7}, k8=51) for PRE_FI={fi_masks}...", flush=True)
    solved = None
    for t2 in range(1000):
        w2 = rng.getrandbits(26)
        l2 = _mask_eval(Xh1, w2)
        q_w3 = []
        ok_both = True
        for qv in (0, 1):
            q_idx = [h1_rows[i] for i in range(len(h1_rows)) if l2[i] == qv]
            q_y = [h1_y[i] for i in range(len(h1_rows)) if l2[i] == qv]
            if len(q_idx) > 74: ok_both = False; break
            Xq = X[q_idx]
            w3_hit = None
            for t3 in range(1200):
                w3 = rng.getrandbits(26)
                l3 = _mask_eval(Xq, w3)
                s0 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 0]
                if len(s0) > 35 or len(q_idx) - len(s0) > 35: continue
                y0 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 0]
                if not is_affine_idx(s0, y0): continue
                s1 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 1]
                y1 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 1]
                if is_affine_idx(s1, y1):
                    w3_hit = w3; break
            if w3_hit is None: ok_both = False; break
            q_w3.append(w3_hit)
        if ok_both:
            solved = (w2, q_w3[0], q_w3[1])
            break
    if solved is not None:
        print(f"  *** FULL FOLD_K -1.00 T WIN VERIFIED!! ***", flush=True)
        print(f"      PRE_FI = {fi_masks}", flush=True)
        print(f"      H0 w2_0 = {best_w2[1]} (surv k7={best_w2[0]}, AFFINE -> 2 T!)", flush=True)
        print(f"      H1 = {solved} (4 T!)", flush=True)
        break
