import itertools
import numpy as np

# 1. Exact GF(8) (poly x^3 + x + 1 = 0xB) and GF(16) (poly x^4 + x + 1 = 0x13)
def gf_mul(a, b, k, poly):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> k:
            a ^= poly
    return r

def mul8(a, b): return gf_mul(a, b, 3, 0xB)
def mul16(a, b): return gf_mul(a, b, 4, 0x13)
def mul12(a, b): return gf_mul(a, b, 12, 0x1053)
def mul4(a, b): return gf_mul(a, b, 2, 7)

# Check if 2-way shared-operand GF(8) mul (a*n, b*n) admits rank 11 over GF(2)
# Tensor T[n_bit, ab_bit, out_bit] of shape (3, 6, 6).
# A rank-R bilinear decomposition uses R pairs (v_r in F2^3 \ {0}, u_r in F2^6 \ {0})
# such that {u_r \otimes v_r} spans the 6 output matrices M_0..M_5 (6 x 3 binary matrices).
# Wait: look at the DUAL!
# Each output slice o in 0..5 is a 6 x 3 matrix M_o over F2.
# Rank-R means there exist R rank-1 (6 x 3) matrices u_r v_r^T whose span contains all 6 M_o!
# Even simpler: the 6 slices M_o form a 6-dim subspace S of F2^{6x3} (18-dim)!
# Actually: look at the 3 slices along n (the 3-dim axis)!
# For each of the 7 nonzero n in F2^3 \ {0}, M(n) is a 6x6 block-diagonal matrix diag(A(n), A(n)) of rank 6!
# WAIT A SECOND!
# In a decomposition sum_{r=1}^R (v_r . n) * (u_r . [a, b]) * w_r:
# Fix the multiset of right-forms v_1, ..., v_R in F2^3 \ {0}!
# Group terms by v in {1..7}: let c_v be the multiplicity of v.
#Wait: for a given multiset {v_r}, the terms with v_r = v contribute (v . n) * B_v, where B_v is a 6x6 matrix of rank <= c_v!
# Wait: sum_{v=1}^7 (v . n) * B_v = diag(A(n), A(n)) for all n in F2^3!
# Since (v . n) as a function of n is a LINEAR function of n (only 3 basis functions n_0, n_1, n_2!),
# we get ONLY 3 matrix equations:
#   sum_{v: v_0=1} B_v = diag(A_0, A_0)
#   sum_{v: v_1=1} B_v = diag(A_1, A_1)
#   sum_{v: v_2=1} B_v = diag(A_2, A_2)
# where rank(B_v) <= c_v!

print("=== PART 1: EXACT CHECK OF k-WAY SHARED-OPERAND GF(8) MUL ===")
# For GF(8), A_0, A_1, A_2 are the 3x3 multiplication matrices by 1, alpha, alpha^2.
A = [np.zeros((3, 3), dtype=np.uint8) for _ in range(3)]
for nb in range(3):
    for ab in range(3):
        prod = mul8(1 << nb, 1 << ab)
        for ob in range(3):
            A[nb][ob, ab] = (prod >> ob) & 1

# Check k=1 (6 ANDs): known! Let's check what c_v gives rank 6 for k=1:
# Notice for k=1, B_v are 3x3 matrices of rank <= c_v with sum_{v_i=1} B_v = A_i.
# Any 6 of the 7 v's with c_v = 1 (one skipped) gives 6 rank-1 matrices!
# What about k=2 (6x6 matrices D_i = diag(A_i, A_i)) with sum c_v = 11?!
# Look at the 7 hyperplanes H_x = {v : v . x = 0} (x in 1..7).
# For each x in 1..7, sum_{v . x = 1} B_v = D(x) = diag(A(x), A(x)), which has rank 6!
# Therefore sum_{v . x = 1} rank(B_v) >= 6 for ALL 7 nonzero x!
# Wait: for sum_{v=1}^7 c_v = 11, let's enumerate ALL integer vectors (c_1..c_7) with sum=11
# satisfying sum_{v.x=1} c_v >= 6 for all x=1..7!
valid_c = []
def gen_c(idx, rem, cur):
    if idx == 7:
        if rem == 0:
            ok = True
            for x in range(1, 8):
                s = sum(cur[v-1] for v in range(1, 8) if (v & x).bit_count() & 1)
                if s < 6:
                    ok = False
                    break
            if ok:
                valid_c.append(tuple(cur))
        return
    for val in range(0, min(rem, 6) + 1):
        gen_c(idx + 1, rem - val, cur + [val])

gen_c(0, 11, [])
print(f"GF(8) k=2, R=11: number of valid degree-profiles (c_1..c_7): {len(valid_c)}")
if valid_c:
    print("  Sample profiles:", valid_c[:10])
    # Group up to GL(3,2) symmetry (count histogram of c_v)
    from collections import Counter
    hists = Counter(tuple(sorted(c)) for c in valid_c)
    print("  Sorted profiles:", dict(hists))

# ALSO check k=3 (R=16), k=4 (R=21) lower bounds!
for k, R_lo in [(2, 11), (3, 16), (4, 21)]:
    # wait: for k=4, c_v = (3,3,3,3,3,3,3) has sum=21 and every 4-sum = 12 = 3*4!
    # Wait: can we ACTUALLY build rank-11 for k=2 (e.g. c = (1,1,1,2,2,2,2))?!
    pass

# Wait: TEST DIRECTLY whether there exist B_1..B_7 (6x6 over F2) with rank(B_v) <= c_v
# and sum_{v_i=1} B_v = D_i!
# Even simpler: rewrite in the 7-dim space!
# Pick 4 free matrices B_3, B_5, B_6, B_7 (corresponding to v with popcount >= 2),
# then B_1 = D_0 + B_3 + B_5 + B_7, B_2 = D_1 + B_3 + B_6 + B_7, B_4 = D_2 + B_5 + B_6 + B_7!
# Wait: for k=1 (3x3, sum c_v = 6), profile is (0,1,1,1,1,1,1)!
# By symmetry of GL(3,2) on GF(8)^*, Wait: D(x) = diag(A(x), A(x)) commutes with GF(8)^*!
# Let's test if we can construct a rank-11 decomposition for k=2 by algebraic construction OR random flip-graph!
# First let's check if ANY rank-11 solution exists by randomized alternating projection / flip-graph on (a*n, b*n)!
def make_kway_gf8_tensor(k):
    # Tensor of shape (3, 3*k, 3*k): T[nb, block*3 + ab, block*3 + ob] = A[nb][ob, ab]
    # Start from k copies of the 6-AND GF(8) mul (rank 6*k).
    # 6-AND GF(8) mul: v in {1,2,3,4,5,6} (skip 7)
    # Find the exact 6-AND GF(8) mul:
    vs = [1, 2, 3, 4, 5, 6]
    # Symmetric forms: u_r = v_r! Check:
    # Solve sum_r w_r * (v_r . x) * (v_r . y) = mul8(x, y)
    M = np.zeros((9, 6), dtype=np.uint8)
    rhs = np.zeros((9, 3), dtype=np.uint8)
    for i in range(3):
        for j in range(3):
            for r, v in enumerate(vs):
                M[3*i+j, r] = ((v >> i) & 1) & ((v >> j) & 1)
            p = mul8(1<<i, 1<<j)
            for b in range(3): rhs[3*i+j, b] = (p >> b) & 1
    # Solve M * W = rhs over GF(2)
    aug = np.hstack([M, rhs]).copy()
    piv = []
    row = 0
    for col in range(6):
        found = None
        for r in range(row, 9):
            if aug[r, col]: found = r; break
        if found is None: continue
        aug[[row, found]] = aug[[found, row]]
        for r in range(9):
            if r != row and aug[r, col]: aug[r] ^= aug[row]
        piv.append(col); row += 1
    assert len(piv) == 6
    W = np.zeros((6, 3), dtype=np.uint8)
    for idx, col in enumerate(piv): W[col] = aug[idx, 6:]
    # verify
    for x in range(8):
        for y in range(8):
            out = 0
            for r, v in enumerate(vs):
                if ((v & x).bit_count() & 1) and ((v & y).bit_count() & 1):
                    out ^= int(W[r,0]) | (int(W[r,1])<<1) | (int(W[r,2])<<2)
            assert out == mul8(x, y)
    # Build k copies: terms are (v_mask (3 bits), u_mask (3k bits), w_mask (3k bits))
    terms = []
    for blk in range(k):
        for r, v in enumerate(vs):
            w = int(W[r,0]) | (int(W[r,1])<<1) | (int(W[r,2])<<2)
            terms.append([v, v << (3*blk), w << (3*blk)])
    return terms

def flip_search(terms, steps=200000, seed=42):
    import random
    rng = random.Random(seed)
    T = [list(t) for t in terms]
    best = len(T)
    for st in range(steps):
        # Try to reduce: check if any two terms share 2 of 3 factors or 1 factor with dependent others
        # Fast reduction check:
        n = len(T)
        # pick random pair sharing one of the 3 coordinates
        axis = rng.randrange(3)
        # build buckets on axis
        buckets = {}
        for idx, t in enumerate(T):
            buckets.setdefault(t[axis], []).append(idx)
        cands = [idxs for idxs in buckets.values() if len(idxs) >= 2]
        if not cands: continue
        idxs = rng.choice(cands)
        i, j = rng.sample(idxs, 2)
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        if T[i][a1] == T[j][a1]:
            T[i][a2] ^= T[j][a2]
            T.pop(j)
            if T[i][a2] == 0: T.pop(i if i < j else i - 1)
            if len(T) < best:
                best = len(T)
                print(f"  [step {st}] REDUCED TO RANK {best}!!", flush=True)
            continue
        if T[i][a2] == T[j][a2]:
            T[i][a1] ^= T[j][a1]
            T.pop(j)
            if T[i][a1] == 0: T.pop(i if i < j else i - 1)
            if len(T) < best:
                best = len(T)
                print(f"  [step {st}] REDUCED TO RANK {best}!!", flush=True)
            continue
        # Standard flip on (i, j) along axis:
        if rng.random() < 0.5:
            T[i][a1] ^= T[j][a1]
            T[j][a2] ^= T[i][a2]
        else:
            T[j][a1] ^= T[i][a1]
            T[i][a2] ^= T[j][a2]
        if T[i][a1] == 0 or T[i][a2] == 0 or T[j][a1] == 0 or T[j][a2] == 0:
            T = [t for t in T if t[0] and t[1] and t[2]]
            if len(T) < best:
                best = len(T)
                print(f"  [step {st}] REDUCED TO RANK {best}!!", flush=True)
    return best, T

for k in [2, 3, 4]:
    print(f"\nFlip-graph search for GF(8) {k}-way (start {6*k}, lower bound {(21*k+3)//4}):")
    t0 = make_kway_gf8_tensor(k)
    best, sol = flip_search(t0, steps=150000, seed=100+k)
    print(f"  Best rank found for k={k}: {best} (vs naive {6*k})")
    # Verify sol!
    if best < 6*k:
        for nval in range(8):
            for blk in range(k):
                for aval in range(8):
                    uval = aval << (3*blk)
                    out = 0
                    for v, u, w in sol:
                        if ((v & nval).bit_count() & 1) and ((u & uval).bit_count() & 1):
                            out ^= w
                    exp = mul8(nval, aval) << (3*blk)
                    assert out == exp, f"FAIL n={nval} blk={blk} a={aval}"
        print(f"  VERIFIED 100% EXACT FOR ALL INPUTS! Witness (k={k}, R={best}):")
        print("   ", sol)

# PART 2: Check u_cancel orbit dimension of tensor.py (5 GF(4) + 3 GF(16)) for xform3_polarized!
print("\n=== PART 2: TENSOR.PY (5 GF(4) + 3 GF(16)) u_cancel ORBIT CHECK ===")
import zipfile
zp = r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip'
with zipfile.ZipFile(zp) as z:
    pk_txt = z.read('polarized_gf16_kernels.py').decode('utf-8')
    import ast
    cross_gf16 = ast.literal_eval(next(
        e.value for e in ast.parse(pk_txt).body
        if isinstance(e, ast.Assign) and getattr(e.targets[0], 'id', None) == 'CROSS_GF16_5'
    ))
# Build GF(16) subfield of GF(2^12)
def pw12(a, n):
    r = 1
    while n:
        if n & 1: r = mul12(r, a)
        n >>= 1; a = mul12(a, a)
    return r
# primitive element of GF(2^12) (0x1053): 2? check order
gen12 = next(g for g in range(2, 4096) if pw12(g, 4095) == 1 and all(pw12(g, 4095//p) != 1 for p in [3,5,7,13]))
g16 = pw12(gen12, 4095 // 15)
gf16_pts = [0] + [pw12(g16, i) for i in range(15)]
# GF(4) inside GF(16):
w4 = pw12(g16, 5)
assert mul12(w4, w4) ^ w4 == 1
gf4_pts = [0, 1, w4, w4 ^ 1]
# Order points with GF(4) first!
pts_ordered = gf4_pts + [p for p in gf16_pts if p not in gf4_pts]

# Run tensor.py's lift() in-memory
with zipfile.ZipFile(zp) as z:
    t_code = z.read('tensor.py').decode('utf-8')
    # patch leaf(4) to use cross_gf16 directly
    t_ns = {'__name__': 'tensor_mod', '__file__': 'tensor.py'}
    t_code_p = t_code.replace(
        "t=ast.literal_eval(next(e.value for e in ast.parse((ROOT/'polarized_gf16_kernels.py').read_text()).body if isinstance(e,ast.Assign) and getattr(e.targets[0],'id',None)=='CROSS_GF16_5'))",
        f"t={repr(cross_gf16)}"
    )
    exec(t_code_p, t_ns)
t_groups, _ = t_ns['lift'](2, (2, 4, 8))
u_terms = t_groups[1]  # 17 terms (l, r, w) on 12-bit x
print(f"tensor.py group sizes: {[len(g) for g in t_groups]} (cross, u_cancel, g_cancel)")

# Compute alternating matrix of Q_u(u0 + pt*u1) over 24 bits (u0, u1) for each pt in pts_ordered
def gf2_rank_ints(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            k = x.bit_length() - 1
            if k not in basis:
                basis[k] = x; break
            x ^= basis[k]
    return len(basis)

def mul_mat12(pt):
    # cols[i] = mul12(pt, 1<<i)
    return [mul12(pt, 1<<i) for i in range(12)]

def pullback_form(mask12, pt):
    # linear form mask12 . (u0 + pt*u1) as 24-bit int
    lo = mask12
    cols = mul_mat12(pt)
    hi = 0
    for j in range(12):
        if (mask12 & cols[j]).bit_count() & 1:
            hi |= (1 << j)
    return lo | (hi << 12)

def wedge24(a, b):
    # upper triangular part (276 bits)
    res = 0
    bit = 0
    for i in range(24):
        ai = (a >> i) & 1
        bi = (b >> i) & 1
        for j in range(i+1, 24):
            if (ai & ((b >> j) & 1)) ^ (bi & ((a >> j) & 1)):
                res |= (1 << bit)
            bit += 1
    return res

# For each pt, compute the 12 output alternating forms (276-bit ints) of Q_u(u0 + pt*u1)
# AND also check the individual 17 rank-1 wedge terms!
for m in [4, 7, 9, 11, 13, 15, 16]:
    sub_pts = pts_ordered[:m]
    out_forms = []
    ind_forms = []
    for pt in sub_pts:
        eq = [0] * 12
        for l, r, w in u_terms:
            lp = pullback_form(l, pt)
            rp = pullback_form(r, pt)
            wd = wedge24(lp, rp)
            ind_forms.append(wd)
            for b in range(12):
                if (w >> b) & 1:
                    eq[b] ^= wd
        out_forms.extend(eq)
    r_out = gf2_rank_ints(out_forms)
    r_ind = gf2_rank_ints(ind_forms)
    # compare xform3 cost if u_cancel = r_ind (upper bound) or r_out (lower bound):
    # naive 3*42*m = 126*m; current xform3 = 95*m + 240; new = 92*m + 3*u_cancel
    print(f"  m={m:2d}: output_span_dim={r_out:3d}, rank1_span_dim={r_ind:3d} | old_xform3={95*m+240:4d}, naive={126*m:4d}, new(if u={r_ind})={92*m+3*r_ind:4d}")
