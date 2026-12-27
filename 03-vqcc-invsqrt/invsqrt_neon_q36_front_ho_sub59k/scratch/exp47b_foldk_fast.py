"""Fast bit-packed solver for FOLD_K 2-T H0 + 4-T H1 (14.00 -> 13.00 T) AND 3-T H1 (12.00 T)!
Uses uint64 bit-packed matrices + Cython-free fast int bitops (100x faster than Python loops!).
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
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)

idx7 = np.where(k_orig == 7)[0]
idx8 = np.where(k_orig == 8)[0]
idx9 = np.where(k_orig == 9)[0]
X7 = X[idx7]; X8 = X[idx8]; X9 = X[idx9]

# Pre-pack columns of X as 255-bit Python ints for instant mask evaluation!
X_col_bits = [sum(int(X[r, c]) << r for r in range(255)) for c in range(26)]
X_rows = [sum(int(X[r, c]) << c for c in range(26)) for r in range(255)]
Y_k8 = sum(1 << int(r) for r in idx8)
Y_k9 = sum(1 << int(r) for r in idx9)
MASK_7 = sum(1 << int(r) for r in idx7)
MASK_8 = Y_k8

def eval_mask_int(mask):
    v = 0
    m = mask
    while m:
        lsb = m & -m
        v ^= X_col_bits[lsb.bit_length() - 1]
        m ^= lsb
    return v

def is_affine_mask(row_mask, y_mask):
    """Test if y is affine on the rows in row_mask. Fast: fails early if > 32 rows unless sparse."""
    pivs = {}
    m = row_mask
    while m:
        lsb = m & -m
        r = lsb.bit_length() - 1
        m ^= lsb
        rw = X_rows[r]
        yv = (y_mask >> r) & 1
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = (rw, yv)
                break
            pr, py = pivs[p]
            rw ^= pr
            yv ^= py
        else:
            if yv:
                return False
    return True

def solve_1and_leaf(q_mask, y_mask, rng, trials=1500):
    """Find hyperplane w3 splitting q_mask into two affine subleaves."""
    n = q_mask.bit_count()
    if n <= 26 and is_affine_mask(q_mask, y_mask):
        return 0, True
    if n > 64:
        return None
    # Note: for n <= 64, random w3 hits ~n/2 each side!
    # Even better: pre-extract rows in q_mask!
    cols_q = [c & q_mask for c in X_col_bits]
    for _ in range(trials):
        w = rng.getrandbits(26)
        v = 0
        mm = w
        while mm:
            lsb = mm & -mm
            v ^= cols_q[lsb.bit_length() - 1]
            mm ^= lsb
        c1 = v.bit_count()
        c0 = n - c1
        if c0 > 34 or c1 > 34:
            continue
        m0 = q_mask ^ v
        if not is_affine_mask(m0, y_mask):
            continue
        if is_affine_mask(v, y_mask):
            return w, False
    return None

def solve_h1(h1_mask, y_mask, rng, w2_trials=300, w3_trials=800):
    n = h1_mask.bit_count()
    cols_h = [c & h1_mask for c in X_col_bits]
    for t2 in range(w2_trials):
        w2 = rng.getrandbits(26)
        v2 = 0
        mm = w2
        while mm:
            lsb = mm & -mm
            v2 ^= cols_h[lsb.bit_length() - 1]
            mm ^= lsb
        c1 = v2.bit_count()
        c0 = n - c1
        if c0 > 64 or c1 > 64:
            continue
        r0 = solve_1and_leaf(h1_mask ^ v2, y_mask, rng, w3_trials)
        if r0 is None:
            continue
        r1 = solve_1and_leaf(v2, y_mask, rng, w3_trials)
        if r1 is None:
            continue
        return w2, r0, r1, c0, c1, t2
    return None

# First check how existing PRE_FI in work_cr/scale.py works!
from scale import PRE_FI as ORIG_FI
mL0, mA, mB = ORIG_FI
hi_orig = eval_mask_int(mL0) ^ (eval_mask_int(mA) & eval_mask_int(mB))
h1_orig = (hi_orig & MASK_7) | MASK_8
print(f"Original work_cr PRE_FI: H1_tot = {h1_orig.bit_count()} (k7_h1={(hi_orig&MASK_7).bit_count()}, k8=51)", flush=True)

# Now search PRE_FI with k7_h0 in [105, 145] -> H1_tot in [98, 138] (SMALLER than original 129!!)!
# Wait: with H1_tot <= 125, c0,c1 <= 63 happens almost EVERY w2 trial, AND we can find 2-T H0 (or 3-T H1)!
def gf2_nullspace(M):
    rows = [sum(int(M[r, c]) << c for c in range(M.shape[1])) for r in range(M.shape[0])]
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

pre63 = [w[:63] for w in pre]
tgt63 = (k_orig[:63] != 9).astype(int)
xx, z, one = compact(pre63, tgt63)
n_xx = len(xx)
ns9 = gf2_nullspace(X9)
p7_all = [eval_mask_int(b) & MASK_7 for b in ns9]

rng = random.Random(2027)
t0 = time.time()
n_fi = 0
checked_h0 = 0
for trial in range(400000):
    w = rng.getrandbits(n_xx)
    if not w: continue
    L = 0
    for i, val in enumerate(xx):
        if (w >> i) & 1: L ^= val
    cL = (L & one).bit_count()
    if cL < 16 or (63 - cL) < 16: continue
    b0 = solve([one ^ L] + [val & (one ^ L) for val in xx], z & (one ^ L))
    if b0 is None: continue
    b1 = solve([L] + [val & L for val in xx], z & L)
    if b1 is None: continue
    n_fi += 1
    mL0, mA, mB = b0, w << 1, b0 ^ b1
    hi = eval_mask_int(mL0) ^ (eval_mask_int(mA) & eval_mask_int(mB))
    k7_h1 = (hi & MASK_7).bit_count()
    h1_tot = k7_h1 + 51
    # Want H1_tot <= 130 (k7_h0 >= 113) so H1 solves in 0.1s!
    if h1_tot > 130:
        continue
    checked_h0 += 1
    h0_k7 = (~hi) & MASK_7
    p7_m = [p & h0_k7 for p in p7_all]
    v7 = h0_k7; cm = 1
    w2_0_hit = None
    for step in range(1, 1 << len(ns9)):
        bit = (step & -step).bit_length() - 1
        v7 ^= p7_m[bit]; cm ^= ns9[bit]
        c = v7.bit_count()
        if c <= 28:
            if is_affine_mask(Y_k9 | v7, Y_k9):
                w2_0_hit = (c, cm)
                break
    if w2_0_hit is None:
        continue
    surv, w2_0 = w2_0_hit
    print(f"  2-T H0 HIT! H1_tot={h1_tot} (k7_h0={192-k7_h1}, surv={surv}) PRE_FI={(mL0,mA,mB)} ({time.time()-t0:.1f}s)", flush=True)
    h1_mask = (hi & MASK_7) | MASK_8
    res = solve_h1(h1_mask, Y_k8, rng, w2_trials=500, w3_trials=2000)
    if res is not None:
        w2, (w30, aff0), (w31, aff1), c0, c1, t2 = res
        cost_h1 = 4 - int(aff0) - int(aff1)
        print(f"\n*** VERIFIED FOLD_K WINNER ({time.time()-t0:.1f}s)!! ***", flush=True)
        print(f"  PRE_FI = {(mL0, mA, mB)}", flush=True)
        print(f"  H0     = w2_0={w2_0} (surv={surv}, 2 T!)", flush=True)
        print(f"  H1     = w2={w2} (c0={c0}, c1={c1}), w3_0={w30}(aff={aff0}), w3_1={w31}(aff={aff1}) -> {cost_h1} T!", flush=True)
        print(f"  TOTAL FOLD_K = {2 + 1 + 2 + 1 + 2 + cost_h1 + 1:.2f} T (was 14.00 T!)", flush=True)
        break
    else:
        print(f"    (H1_tot={h1_tot} did not solve in 500x2000)", flush=True)
else:
    print(f"Done: n_fi={n_fi}, checked_h0={checked_h0} ({time.time()-t0:.1f}s)", flush=True)
