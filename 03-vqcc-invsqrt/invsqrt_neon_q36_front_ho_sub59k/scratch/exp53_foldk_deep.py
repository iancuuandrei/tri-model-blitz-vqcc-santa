"""Fast bit-packed FOLD_K search for -1.00 T (13.00 T) and -2.00 T (12.00 T)!
Tests TWO regimes:
  Regime A: H1_tot in [131, 152] with 2-T H0 (surv <= 30, affine!) + 4-T H1 (c0,c1 <= 78)!
  Regime B: H1_tot <= 115 with 3-T H0 (zero leaf + 1-AND) + 3-T H1 (1 affine quarter + 1 1-AND quarter, OR rank-2 quad)!
Also tests direct quadratic_min rank of [k>=8] on all 255 rows of pre!
"""
import sys, random, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from rare import cols
from prefix import compact, solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(len(x), dtype=np.int64)] + pre)

idx7 = np.where(k_orig == 7)[0]
idx8 = np.where(k_orig == 8)[0]
idx9 = np.where(k_orig == 9)[0]
X9 = X[idx9]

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

def solve_1and_leaf(q_mask, y_mask, rng, trials=1500, max_sub=36):
    n = q_mask.bit_count()
    if n <= 36 and is_affine_mask(q_mask, y_mask):
        return 0, True
    if n > 2 * max_sub:
        return None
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
        if c0 > max_sub or c1 > max_sub:
            continue
        if not is_affine_mask(q_mask ^ v, y_mask):
            continue
        if is_affine_mask(v, y_mask):
            return w, False
    return None

def solve_h1_4T(h1_mask, y_mask, rng, w2_trials=400, w3_trials=1200):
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
        if c0 > 74 or c1 > 74:
            continue
        r0 = solve_1and_leaf(h1_mask ^ v2, y_mask, rng, w3_trials, max_sub=38)
        if r0 is None:
            continue
        r1 = solve_1and_leaf(v2, y_mask, rng, w3_trials, max_sub=38)
        if r1 is None:
            continue
        return w2, r0, r1, c0, c1, t2
    return None

def solve_h1_3T(h1_mask, y_mask, rng, w2_trials=2000, w3_trials=1500):
    """3-T Half 1: one side AFFINE (<= 34 rows), other side 1-AND (<= 72 rows)!"""
    n = h1_mask.bit_count()
    if n > 106:
        return None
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
        # Check if smaller side is affine!
        if c0 <= 36 and c1 <= 72:
            if is_affine_mask(h1_mask ^ v2, y_mask):
                r1 = solve_1and_leaf(v2, y_mask, rng, w3_trials, max_sub=37)
                if r1 is not None:
                    return w2, (0, True), r1, c0, c1, t2
        elif c1 <= 36 and c0 <= 72:
            if is_affine_mask(v2, y_mask):
                r0 = solve_1and_leaf(h1_mask ^ v2, y_mask, rng, w3_trials, max_sub=37)
                if r0 is not None:
                    return w2, r0, (0, True), c0, c1, t2
    return None

# First test Regime A on our ALREADY-FOUND H1_tot=152 hit plus search H1_tot in [131, 148]!
pre63 = [w[:63] for w in pre]
tgt63 = (k_orig[:63] != 9).astype(int)
xx, z, one = compact(pre63, tgt63)
n_xx = len(xx)
ns9 = gf2_nullspace(X9)
p7_all = [eval_mask_int(b) & MASK_7 for b in ns9]

rng = random.Random(31415)
t0 = time.time()
print("=== REGIME A & B: Scanning PRE_FI for 2-T H0 (H1_tot<=150) OR 3-T H1 (H1_tot<=106) ===", flush=True)
n_fi = 0
hits_A = 0
hits_B = 0
for trial in range(600000):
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

    # REGIME B: H1_tot <= 104 -> try 3-T H1!
    if h1_tot <= 104:
        hits_B += 1
        h1_mask = (hi & MASK_7) | MASK_8
        r3 = solve_h1_3T(h1_mask, Y_k8, rng, w2_trials=3000, w3_trials=1500)
        if r3 is not None:
            print(f"  *** REGIME B 3-T H1 HIT!! H1_tot={h1_tot} PRE_FI={(mL0,mA,mB)} r3={r3} ({time.time()-t0:.1f}s) ***", flush=True)
            # Now solve 3-T H0 (zero-leaf + 1-AND) or 2-T H0!
            h0_k7 = (~hi) & MASK_7
            p7_m = [p & h0_k7 for p in p7_all]
            v7 = h0_k7; cm = 1
            best_h0 = None
            for step in range(1, 1 << len(ns9)):
                bit = (step & -step).bit_length() - 1
                v7 ^= p7_m[bit]; cm ^= ns9[bit]
                c = v7.bit_count()
                if best_h0 is None or c < best_h0[0]:
                    best_h0 = (c, cm, v7)
            surv, w2_0, v7_best = best_h0
            r_h0 = solve_1and_leaf(Y_k9 | v7_best, Y_k9, rng, trials=5000, max_sub=38)
            print(f"    H0 best surv={surv}, w2_0={w2_0}, H0 leaf={r_h0}", flush=True)
            if r_h0 is not None:
                cost_h0 = 2 if r_h0[1] else 3
                print(f"  *** FULL REGIME B WINNER! FOLD_K = {2+1+2+1+cost_h0+3+1:.2f} T!! ***", flush=True)
                break

    # REGIME A: H1_tot in [131, 146] -> scan for 2-T H0 (surv <= 30, affine!), then 4-T H1!
    if 131 <= h1_tot <= 146:
        h0_k7 = (~hi) & MASK_7
        p7_m = [p & h0_k7 for p in p7_all]
        v7 = h0_k7; cm = 1
        w2_0_hit = None
        for step in range(1, 1 << len(ns9)):
            bit = (step & -step).bit_length() - 1
            v7 ^= p7_m[bit]; cm ^= ns9[bit]
            c = v7.bit_count()
            if c <= 30:
                if is_affine_mask(Y_k9 | v7, Y_k9):
                    w2_0_hit = (c, cm)
                    break
        if w2_0_hit is not None:
            hits_A += 1
            surv, w2_0 = w2_0_hit
            print(f"  REGIME A 2-T H0 #{hits_A}: H1_tot={h1_tot} (surv={surv}) PRE_FI={(mL0,mA,mB)} ({time.time()-t0:.1f}s)", flush=True)
            h1_mask = (hi & MASK_7) | MASK_8
            r4 = solve_h1_4T(h1_mask, Y_k8, rng, w2_trials=800, w3_trials=2000)
            if r4 is not None:
                w2, r0, r1, c0, c1, t2 = r4
                cost_h1 = 4 - int(r0[1]) - int(r1[1])
                print(f"\n*** FULL REGIME A WINNER!! ({time.time()-t0:.1f}s) ***", flush=True)
                print(f"  PRE_FI = {(mL0, mA, mB)}", flush=True)
                print(f"  H0     = w2_0={w2_0} (surv={surv}, 2 T!)", flush=True)
                print(f"  H1     = w2={w2} (c0={c0}, c1={c1}), r0={r0}, r1={r1} -> {cost_h1} T!", flush=True)
                print(f"  TOTAL FOLD_K = {2+1+2+1+2+cost_h1+1:.2f} T (was 14.00 T!)", flush=True)
                break
    if time.time() - t0 > 95:
        break
print(f"Summary: n_fi={n_fi}, hits_A={hits_A}, hits_B={hits_B} ({time.time()-t0:.1f}s)", flush=True)
