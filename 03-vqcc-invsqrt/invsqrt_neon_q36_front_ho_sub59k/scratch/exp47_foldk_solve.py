"""Test the 7 already-found 2-T Half 0 PRE_FI hits for a 4-T (or 3-T!) Half 1 -> FOLD_K: 14.00 -> 13.00 T (or 12.00 T)!"""
import sys, random, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from rare import cols
from scale import _mask_eval

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)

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

# 6 unique PRE_FI hits from exp45, sorted by H1_tot ascending:
candidates = [
    (4233957, 52935294, 4539888),    # H1_tot=152 (k7_h0=91)
    (1263603, 57818262, 11338238),   # H1_tot=155 (k7_h0=88)
    (54336683, 12741094, 52930433),  # H1_tot=156 (k7_h0=87)
    (16152140, 47892416, 3384609),   # H1_tot=163 (k7_h0=80)
    (33923202, 11732048, 37261318),  # H1_tot=164 (k7_h0=79)
    (665284, 65657200, 13015985),    # H1_tot=165 (k7_h0=78)
]

ns9 = gf2_nullspace(X9)
p7_all = [pack_bits(_mask_eval(X7, b)) for b in ns9]
rng = random.Random(777)

for mL0, mA, mB in candidates:
    hi = _mask_eval(X, mL0) ^ (_mask_eval(X, mA) & _mask_eval(X, mB))
    assert np.array_equal(hi[:63], (k_orig[:63] != 9).astype(int))
    hi7 = hi[idx7]
    # Recover exact best w2_0 (min surv with affine active leaf)
    h0_mask = pack_bits(1 - hi7)
    p7_m = [p & h0_mask for p in p7_all]
    v7 = h0_mask; cm = 1
    best_h0 = None
    for step in range(1, 1 << len(ns9)):
        bit = (step & -step).bit_length() - 1
        v7 ^= p7_m[bit]; cm ^= ns9[bit]
        c = v7.bit_count()
        if c <= 28:
            act7 = [int(idx7[i]) for i in range(192) if (v7 >> i) & 1]
            if is_affine_idx(list(idx9) + act7, [1]*12 + [0]*len(act7)):
                if best_h0 is None or c < best_h0[0]:
                    best_h0 = (c, cm)
    assert best_h0 is not None
    surv, w2_0 = best_h0
    h1_rows = [int(idx7[i]) for i in range(192) if hi7[i] == 1] + list(idx8)
    h1_y = [0] * (len(h1_rows) - len(idx8)) + [1] * len(idx8)
    Xh1 = X[h1_rows]
    # Pack Xh1 rows as 26-bit ints for super-fast inner loop via numpy!
    print(f"\nPRE_FI={(mL0,mA,mB)}: H0 w2_0={w2_0} (surv={surv}, 2-T!), H1_tot={len(h1_rows)}", flush=True)
    t0 = time.time()
    # Fast vectorized w2 sampling
    solved = None
    for t2 in range(4000):
        w2 = rng.getrandbits(26)
        l2 = _mask_eval(Xh1, w2)
        c0 = int((l2 == 0).sum())
        c1 = len(h1_rows) - c0
        if c0 > 78 or c1 > 78:
            continue
        # Test each half for a 1-AND split (two affine quarters)
        q_w3 = []
        ok_both = True
        for qv in (0, 1):
            q_idx = [h1_rows[i] for i in range(len(h1_rows)) if l2[i] == qv]
            q_y = [h1_y[i] for i in range(len(h1_rows)) if l2[i] == qv]
            # First check if already affine (would give 3-T Half 1!)
            if is_affine_idx(q_idx, q_y):
                q_w3.append((0, True))
                continue
            Xq = X[q_idx]
            w3_hit = None
            # Quick test: sample w3
            for t3 in range(4000):
                w3 = rng.getrandbits(26)
                l3 = _mask_eval(Xq, w3)
                n0 = int((l3 == 0).sum())
                if n0 > 40 or (len(q_idx) - n0) > 40:
                    continue
                s0 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 0]
                y0 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 0]
                if not is_affine_idx(s0, y0):
                    continue
                s1 = [q_idx[i] for i in range(len(q_idx)) if l3[i] == 1]
                y1 = [q_y[i] for i in range(len(q_idx)) if l3[i] == 1]
                if is_affine_idx(s1, y1):
                    w3_hit = (w3, False)
                    break
            if w3_hit is None:
                ok_both = False
                break
            q_w3.append(w3_hit)
        if ok_both:
            solved = (w2, q_w3[0], q_w3[1], c0, c1, t2)
            break
        if (t2 + 1) % 500 == 0:
            print(f"  t2={t2+1} ({time.time()-t0:.1f}s)...", flush=True)
    if solved is not None:
        w2, (w30, aff0), (w31, aff1), c0, c1, t2 = solved
        cost_h1 = 4 - int(aff0) - int(aff1)
        print(f"  *** JACKPOT!! ({time.time()-t0:.1f}s, t2={t2}) ***", flush=True)
        print(f"      PRE_FI = {(mL0, mA, mB)}", flush=True)
        print(f"      H0     = w2_0={w2_0} (surv={surv}, 2 T!)", flush=True)
        print(f"      H1     = w2={w2} (c0={c0}, c1={c1}), w3_0={w30}(aff={aff0}), w3_1={w31}(aff={aff1}) -> {cost_h1} T!", flush=True)
        print(f"      TOTAL FOLD_K = {2 + 1 + 2 + 1 + 2 + cost_h1 + 1:.2f} T (vs 14.00 T!)", flush=True)
        break
    else:
        print(f"  no 4-T H1 in 4000 w2 trials ({time.time()-t0:.1f}s)", flush=True)
