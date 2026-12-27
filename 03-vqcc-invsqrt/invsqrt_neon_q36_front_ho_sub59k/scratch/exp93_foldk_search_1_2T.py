"""FAST HUNT FOR -1.00 TO -2.00 T IN FOLD_K (100% BIT-EXACT, ZERO MARGIN CHANGE)!
1. Check why Baseline Half 1 had 36-pt affine leaf (check rank of X[sel]!).
2. Search 1-product witnesses fi = L0 ^ (A & B) with:
   (a) Half 0 <= 115 pts -> test exact 2-T Half 0 (16,384 hyperplanes in 0.08s!) AND 4-T Half 1!
   (b) Half 1 <= 110 pts -> test 3-T Half 1 (1 affine leaf + 1 1-AND quarter!) AND 3-T (or 2-T!) Half 0!
3. ALSO check direct 2-level / 3-level tree WITHOUT aux_i for [k==9] (3 T) + [k==8] (<=5 T)!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from scale import cols, _mask_eval, _pack, PRE_FI, _fi_from_masks, projection, PRE_SPLIT_TREE
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
y9 = (k_orig == 9).astype(np.int64)
y8 = (k_orig == 8).astype(np.int64)
y7 = (k_orig == 7).astype(np.int64)
m9 = _pack(y9); m8 = _pack(y8); m7 = _pack(y7); all1 = (1 << 255) - 1

def gf2_rank(M):
    piv = {}
    for i in range(M.shape[0]):
        r = sum(int(M[i, j]) << j for j in range(M.shape[1]))
        while r:
            b = r.bit_length() - 1
            if b not in piv: piv[b] = r; break
            r ^= piv[b]
    return len(piv)

def gf2_nullspace(M):
    m, n = M.shape
    A = [sum(int(M[i, j]) << j for j in range(n)) for i in range(m)]
    piv = {}
    for row in A:
        while row:
            b = row.bit_length() - 1
            if b not in piv: piv[b] = row; break
            row ^= piv[b]
    piv_cols = sorted(piv.keys())
    for i, c in enumerate(piv_cols):
        for c2 in piv_cols[i+1:]:
            if (piv[c2] >> c) & 1: piv[c2] ^= piv[c]
    free_cols = [c for c in range(n) if c not in piv]
    basis = []
    for fc in free_cols:
        w = 1 << fc
        for pc, row in piv.items():
            if (row >> fc) & 1: w |= 1 << pc
        basis.append(w)
    return basis

# Prepack X columns for ultra-fast bitmask affine check!
X_col_int = [_pack(X[:, j]) for j in range(26)]
def solve_affine_mask(sel_mask, y_mask):
    """Solve X[sel] @ w = y[sel] using bit-packed masks ONLY (10x faster than NumPy indexing!)."""
    # Filter only bits in sel_mask
    # Actually solve() in prefix.py works on packed ints — if we clear bits outside sel_mask, it solves ONLY on sel_mask!
    cols_s = [c & sel_mask for c in X_col_int]
    return solve(cols_s, y_mask & sel_mask)

# Verify bitmask solver matches baseline!
fi0 = _fi_from_masks(25, PRE_FI)
hi0 = projection(pre, fi0)
(w2_0, w3_01), (w2_1, w3_10, w3_11) = PRE_SPLIT_TREE
mh1 = _pack(hi0)
e_w2 = _pack(_mask_eval(X, w2_1))
e_w30 = _pack(_mask_eval(X, w3_10))
s00 = mh1 & (~e_w2) & (~e_w30)
print(f"Sanity check baseline leaf (36 pts): solve={solve_affine_mask(s00, m8) is not None}, pts={s00.bit_count()}")
# Wait: HOW did a 36-pt leaf solve?! Check its probability!
# In GF(2), a random 36-row x 26-col matrix has 10 linear dependencies among its 36 rows -> prob 2^-10 = 1/1024 that y lies in col space!
# OH!! THAT'S WHY!! 1 in 1,024 random hyperplanes solves a 36-pt leaf, and 1 in 16 solves a 30-pt leaf!
# So a FAST bitmask search trying 50,000 hyperplanes per second can solve up to ~38-pt leaves effortlessly!!

# Fast C-speed vectorized hyperplane generator
rng = np.random.default_rng(123)
ns9 = gf2_nullspace(X[y9 == 1])
ev9 = [_pack(_mask_eval(X, w)) for w in ns9]

# Precompute ALL 16,384 hyperplanes == 1 on k==9!
H9_w = np.empty(1 << len(ns9), dtype=np.int64)
H9_ev = [0] * (1 << len(ns9))
cur_e = all1; cur_w = 1
H9_w[0] = 1; H9_ev[0] = all1
for idx in range(1, 1 << len(ns9)):
    lsb = (idx & -idx).bit_length() - 1
    cur_e ^= ev9[lsb]; cur_w ^= ns9[lsb]
    H9_w[idx] = cur_w; H9_ev[idx] = cur_e

def check_half0_2T(mh0):
    """Exact exhaustive check over all 16,384 hyperplanes == 1 on k==9 for 2-T Half 0 (w2_0 & v0)!"""
    best = (999, 0, 0)
    for idx in range(1, len(H9_ev)):
        surv = H9_ev[idx] & mh0
        cnt = surv.bit_count()
        if cnt <= 36:
            ans = solve_affine_mask(surv, m9)
            if ans is not None:
                return (int(H9_w[idx]), ans, cnt)
        if cnt < best[0]:
            best = (cnt, int(H9_w[idx]), 0)
    return None

# WAIT A SECOND!! Check baseline PRE_FI Half 0 with threshold <= 36? Earlier min surv was 42!
# Wait: what if we ALSO test 2-T Half 0 where w2_0 == 0 is the 0 leaf? That's the SAME (already covered since ns9 has both w and w^1? No, w==1 on k9 has only 1 orientation!).
# Wait: what if v0 ^ (w2_0 & dv) is NOT zero-leaf, it's 1-AND on ALL of Half 0 (`w2_0` splits Half 0 into TWO affine leaves -> 2 T!!)?
# NO, 2 affine leaves + ccx(e, h, g) IS 2 T ONLY IF h = v0 ^ (w2_0 & dv) (`1` AND for w2_0 & dv + `1` CCX for e & h -> 2.00 T!!)!
# Wait: Half 0 has 126 pts -> two halves of 63 pts can't be affine.
# So for 2-T Half 0, we need a ZERO LEAF on w2_0 == 0 AND an affine leaf on w2_0 == 1 (so w2_0 == 1 has <= 38 pts)!

# NOW CHECK: Find 1-product fi = L0 ^ (A & B) (separating k==9 from k==8) with:
#   Half 0 size in [75, 118] -> check 2-T Half 0 (exact 0.1s!) AND 4-T Half 1!
#   Wait: HOW to generate thousands of diverse 1-product fi = L0 ^ (A & B) separating k==9 from k==8?!
#   SUPER CLEAN METHOD:
#   Pick ANY hyperplane L0 (e.g. random 26-bit mask)!
#   On the 63 points (y9 | y8), we want L0 ^ (A & B) == y8!
#   Let err = (L0_ev ^ m8) & (m9 | m8) = the set of points in {k8, k9} where L0 is WRONG!
#   We need (A & B) == 1 on `err`, and (A & B) == 0 on `ok = (m9 | m8) ^ err`!
#   Pick A == 1 on ALL of `err` (exists if |err| <= 25! Wait: random L0 has |err| ~ 31, so pick L0 matching >= 39 of the 63 pts!).
#   EVEN BETTER: Start from ANY subset `err` of size <= 20? NO! Solve L0 on a random 25-pt subset of (m9 | m8) -> then |err| <= 63 - 25 = 38, expected 19!!
#   OH!! GENIUS!! Solve L0 to match 25 random points of (m9|m8): then |err| averages 19 (often 10..18!!)!
#   Then pick A == 1 on `err` with FEWEST hits on `ok` (if hits on `ok` <= 25 - |err|, B EXISTS!!)!

def find_1and_split_fast(sel_mask, y_mask, tries=2000):
    M = sel_mask.bit_count()
    if solve_affine_mask(sel_mask, y_mask) is not None:
        return 0
    if M > 74: return None
    # Precompute fast random linear combinations of X_col_int
    for _ in range(tries):
        w = int(rng.integers(1, 1 << 26))
        ev = 0
        mm = w
        while mm:
            lb = mm & -mm
            ev ^= X_col_int[lb.bit_length() - 1]
            mm ^= lb
        s0 = sel_mask & (~ev)
        s1 = sel_mask & ev
        if s0.bit_count() > 37 or s1.bit_count() > 37: continue
        if solve_affine_mask(s0, y_mask) is not None and solve_affine_mask(s1, y_mask) is not None:
            return w
    return None

def find_half1_tree(mh1, max_cost=4, w2_tries=150, w3_tries=1500):
    M = mh1.bit_count()
    # Try to find w2_1 splitting mh1 into s0, s1 both 1-AND (or one affine -> cost 3!)
    for _ in range(w2_tries):
        w2 = int(rng.integers(1, 1 << 26))
        ev = 0; mm = w2
        while mm:
            lb = mm & -mm; ev ^= X_col_int[lb.bit_length() - 1]; mm ^= lb
        s0 = mh1 & (~ev); s1 = mh1 & ev
        if max_cost == 3:
            # Need one side affine (<=37 pts) and other side 1-AND (<=72 pts)!
            if s0.bit_count() <= 38 and s1.bit_count() <= 72:
                if solve_affine_mask(s0, m8) is not None:
                    w3 = find_1and_split_fast(s1, m8, tries=w3_tries)
                    if w3 is not None: return 3, (w2, 0, w3)
            if s1.bit_count() <= 38 and s0.bit_count() <= 72:
                if solve_affine_mask(s1, m8) is not None:
                    w3 = find_1and_split_fast(s0, m8, tries=w3_tries)
                    if w3 is not None: return 3, (w2, w3, 0)
        else:
            if s0.bit_count() > 74 or s1.bit_count() > 74: continue
            w3_0 = find_1and_split_fast(s0, m8, tries=w3_tries)
            if w3_0 is None: continue
            w3_1 = find_1and_split_fast(s1, m8, tries=w3_tries)
            if w3_1 is not None:
                c = 2 + (0 if w3_0 == 0 else 1) + (0 if w3_1 == 0 else 1)
                return c, (w2, w3_0, w3_1)
    return None

# Generate diverse 1-product fi = L0 ^ (A & B) witnesses!
t0 = time.time()
idx63 = np.nonzero((y9 == 1) | (y8 == 1))[0]
m63 = m9 | m8
cands = []
for trial in range(400):
    # Pick 25 random points from idx63 and solve L0 to match y8 on them
    sub = rng.choice(idx63, size=25, replace=False)
    sm = sum(1 << int(i) for i in sub)
    L0 = solve_affine_mask(sm, m8)
    if L0 is None: continue
    evL0 = _pack(_mask_eval(X, L0))
    err = (evL0 ^ m8) & m63
    ok = m63 ^ err
    ne = err.bit_count()
    if ne == 0 or ne > 20: continue
    # Find A == 1 on err!
    sel_err = np.array([(err >> i) & 1 for i in range(255)], dtype=bool)
    nsA = gf2_nullspace(X[sel_err])
    if len(nsA) < 4: continue
    # Sample up to 64 random A == 1 on err, keep ones with few hits on `ok`
    for _ in range(40):
        # random combination of nsA XORed with 1 (constant 1)
        wA = 1
        r = int(rng.integers(1, 1 << len(nsA)))
        for b in range(len(nsA)):
            if (r >> b) & 1: wA ^= nsA[b]
        evA = _pack(_mask_eval(X, wA))
        hits_ok = evA & ok
        if ne + hits_ok.bit_count() > 25: continue
        # Solve B == 1 on err, B == 0 on hits_ok!
        con = err | hits_ok
        wB = solve_affine_mask(con, err)
        if wB is None: continue
        evB = _pack(_mask_eval(X, wB))
        hi = evL0 ^ (evA & evB)
        assert (hi & m63) == m8
        mh0 = all1 ^ hi
        sz0 = mh0.bit_count()
        sz1 = 255 - sz0
        if 70 <= sz0 <= 122 or sz1 <= 112:
            cands.append((sz0, sz1, L0, wA, wB, mh0, hi))
            break

print(f"Generated {len(cands)} promising PRE_FI witnesses in {time.time()-t0:.1f}s!", flush=True)
sz0s = [c[0] for c in cands]
if sz0s:
    print(f"  Half 0 sizes: min={min(sz0s)}, max={max(sz0s)} | Half 1 sizes: min={255-max(sz0s)}, max={255-min(sz0s)}", flush=True)

# TEST A: Check candidates with small Half 0 (<= 118) for 2-T Half 0 AND 4-T Half 1 (-1.00 T!!)!
cands_h0 = sorted([c for c in cands if c[0] <= 118], key=lambda c: -c[0])  # largest Half 0 first (= smallest Half 1!)
print(f"\n=== Testing {len(cands_h0)} candidates for 2-T Half 0 + 4-T Half 1 (-1.00 T!) ===", flush=True)
tested = 0
for sz0, sz1, L0, wA, wB, mh0, mh1 in cands_h0:
    if sz1 > 144: continue
    tested += 1
    r0 = check_half0_2T(mh0)
    if r0 is not None:
        print(f"  HIT 2-T Half 0! sz0={sz0}, sz1={sz1}, surv={r0[2]} -> testing Half 1 (sz={sz1}) for 4-T...", flush=True)
        r1 = find_half1_tree(mh1, max_cost=4, w2_tries=200, w3_tries=1500)
        if r1 is not None:
            print(f"\n  *** JACKPOT!! FOLD_K CUT BY -{7 - (2 + r1[0]) + 1} T (Half0=2T, Half1={r1[0]}T)!! ***", flush=True)
            print(f"  PRE_FI = ({L0}, {wA}, {wB})", flush=True)
            print(f"  Half0 (2T): w2_0={r0[0]}, v0={r0[1]}, surv={r0[2]}", flush=True)
            print(f"  Half1 ({r1[0]}T): {r1[1]}", flush=True)
            break
        else:
            print(f"    Half 1 (sz={sz1}) did not find 4-T in 200 tries.", flush=True)
    if tested >= 40: break

# TEST B: Check candidates with small Half 1 (<= 112) for 3-T Half 1 (-1.00 T!!)!
cands_h1 = sorted([c for c in cands if c[1] <= 112], key=lambda c: c[1])
print(f"\n=== Testing {len(cands_h1)} candidates for 3-T Half 1 (-1.00 T!) ===", flush=True)
for sz0, sz1, L0, wA, wB, mh0, mh1 in cands_h1[:15]:
    r1 = find_half1_tree(mh1, max_cost=3, w2_tries=200, w3_tries=1500)
    if r1 is not None:
        print(f"  *** JACKPOT 3-T Half 1!! sz0={sz0}, sz1={sz1}, PRE_FI=({L0},{wA},{wB}), Half1={r1} ***", flush=True)
        break
print("Done!", flush=True)
