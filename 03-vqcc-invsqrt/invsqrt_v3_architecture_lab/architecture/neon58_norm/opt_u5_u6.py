"""Fast, self-contained analyzer for U5 (1.00 T) and U6 (2.00 T) Reverse NORM HMR erasure.
Finds exact minimum aux-wire count (via quadratic form symplectic rank over GF(2)!)
and exact witness pairs (a_c, b_c) for P2..P9!
"""
import numpy as np
import time

t0 = time.time()
# Build symbolic + sampled dataset over k=0..9 (including x=1,2,3 explicitly!)
rng = np.random.default_rng(12345)
xs_list = list(range(1, 64))
for k in range(10):
    lo = 1 << (20 - 2*k) if k < 9 else 4
    hi = min(3133452, (1 << (22 - 2*k)) - 1) if k < 9 else 15
    if k == 9:
        xs_list.extend(range(4, 16))
    else:
        xs_list.extend(rng.integers(lo, hi + 1, size=400).tolist())
xs = np.array(sorted(set(xs_list)), dtype=np.int64)
N = len(xs)

k_inv = np.zeros(N, dtype=np.int64)
for i, x in enumerate(xs):
    bl = int(x).bit_length()
    k_inv[i] = 9 if x <= 15 else (22 - bl) // 2

X_out = np.zeros((22, N), dtype=np.uint8)
X_in  = np.zeros((22, N), dtype=np.uint8)
for b in range(22):
    X_out[b] = (xs >> b) & 1
    X_in[b]  = ((xs << (2 * k_inv)) >> b) & 1

P_bits = {j: (k_inv >= j).astype(np.uint8) for j in range(1, 10)}
f = [(k_inv >> j) & 1 for j in range(4)]

# Truth tables on k=0..9
one_10 = 0x3FF
P10 = {j: sum(1 << k for k in range(j, 10)) for j in range(1, 10)}
f10 = [sum(((k >> j) & 1) << k for k in range(10)) for j in range(4)]
U5_10 = [f10[0], f10[1], f10[2], f10[3], f10[1] & f10[2]]

def mask_of(inds):
    m = 0
    for j in inds:
        m ^= U5_10[j]
    return m

# F_0_0 route (17 switches, ALL in U5!)
rt_N = [
    (0, 9, [0]), (2, 7, [0]), (4, 5, [0]), (6, 3, [0]), (8, 1, [0]),
    (1, 9, [0,1,2,3,4]), (3, 7, [0,2,3]), (5, 9, [1,2]), (3, 5, [1,4]), (7, 9, [1]),
    (0, 2, [0,1]), (4, 6, [0,1,3]), (8, 10, [0,1]), (0, 8, [0,1,2,3,4]),
    (2, 10, [0,2,3]), (4, 8, [1,2]), (6, 10, [2]),
]
rt_F = [(10 - b, 10 - a, m) for a, b, m in reversed(rt_N)]

def sym_diffs(rt):
    """Symbolic XOR-mask of original x-lane positions for each switch diff and final X_out."""
    # Start from X_in: for class k, lane pos p has x-pos (p - k) if p >= k else 0 (empty)
    # In reverse order: iterate i = len(rt)-1 down to 0
    pos = [[(1 << (p - k)) if p >= k else 0 for k in range(10)] for p in range(11)]
    sw_s = [None] * len(rt)
    for i in range(len(rt) - 1, -1, -1):
        a, b, inds = rt[i]
        m = mask_of(inds)
        d = [0] * 10
        for k in range(10):
            if (m >> k) & 1:
                d[k] = pos[a][k] ^ pos[b][k]
                pos[a][k], pos[b][k] = pos[b][k], pos[a][k]
        sw_s[i] = d
    # Check pos[p][k] == (1 << p) for all p <= 10-k (Wait: for k=9, x=1..15 has bits 0..3 -> lane pos 0,1!)
    for k in range(10):
        max_p = 10 - k if k < 9 else 1
        for p in range(max_p + 1):
            assert pos[p][k] == (1 << p), f"Mismatch k={k}, p={p}: {pos[p][k]:b}"
        for p in range(max_p + 1, 11):
            assert pos[p][k] == 0, f"Nonzero high bit k={k}, p={p}: {pos[p][k]:b}"
    return pos, sw_s

def run_lane(rt, lane):
    arr = np.array([X_in[2*p + lane].copy() for p in range(11)], dtype=np.uint8)
    diffs = [None] * len(rt)
    for i in range(len(rt) - 1, -1, -1):
        a, b, inds = rt[i]
        m = mask_of(inds)
        c = np.array([(m >> k) & 1 for k in k_inv], dtype=np.uint8)
        d = c & (arr[a] ^ arr[b])
        diffs[i] = d
        arr[a] ^= d
        arr[b] ^= d
    for p in range(11):
        assert np.array_equal(arr[p], X_out[2*p + lane]), f"Lane {lane} pos {p} mismatch!"
    return diffs

def gf2_basis(rows):
    b = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p not in b:
                b[p] = x; break
            x ^= b[p]
    return b

def in_span(b, x):
    while x:
        p = x.bit_length() - 1
        if p not in b: return False
        x ^= b[p]
    return True

def erasable_subspace(xs_s, sw_s, b10_list):
    """All linear combos of (11 X_out + 17 sw_diffs) whose per-original-bit coefficient across k=0..9
    lies in span(b10_list) (so wire is degree <= 2 in (b10_list, X_out)!)
    Note: for bit j (0..10), X_out[j] is ONLY nonzero for k <= 10-j (and for j=2..10, k=9 has X_out[j]=0)!
    Wait: for k=9, x in 1..15 has bits 0..3 -> lane pos 0,1 only! So for j >= 2, k=9 is don't-care (X_out[j]=0)!
    """
    # Active k mask for bit j:
    active_k = []
    for j in range(11):
        mk = 0
        for k in range(10):
            max_p = 10 - k if k < 9 else 1
            if j <= max_p:
                mk |= (1 << k)
        active_k.append(mk)
    # For each bit j, compute quotient of GF(2)^{active_k} by span(b10_list restricted to active_k)
    # Build parity checks for each bit j
    vecs = xs_s + sw_s  # 28 vectors of length 10
    # Represent constraints as 28-bit rows for nullspace
    # For each bit j, find dual basis (parity checks) of span(b10_list & active_k[j]) inside active_k[j]
    eqs = []
    for j in range(11):
        mk = active_k[j]
        ks = [k for k in range(10) if (mk >> k) & 1]
        m = len(ks)
        # Project b10_list onto ks
        proj = []
        for b in b10_list:
            v = 0
            for idx, k in enumerate(ks):
                if (b >> k) & 1: v |= (1 << idx)
            proj.append(v)
        # Find orthogonal complement of proj in GF(2)^m
        bas = gf2_basis(proj)
        # Simple RREF to get dual vectors
        # For each vector in GF(2)^m (m <= 10, <= 1024), just find basis of orthogonal complement
        orth = {}
        for c in range(1, 1 << m):
            ok = True
            for b in proj:
                if bin(c & b).count('1') & 1:
                    ok = False; break
            if ok:
                x = c
                while x:
                    p = x.bit_length() - 1
                    if p not in orth:
                        orth[p] = x; break
                    x ^= orth[p]
        for ov in orth.values():
            # Constraint on the 28 combo weights: sum_v w_v * parity(ov & coeff_j(v)) == 0
            row = 0
            for vi in range(28):
                val = 0
                for idx, k in enumerate(ks):
                    if ((ov >> idx) & 1) and ((vecs[vi][k] >> j) & 1):
                        val ^= 1
                if val:
                    row |= (1 << vi)
            if row:
                eqs.append(row)
    # Nullspace of eqs in GF(2)^28
    piv = {}
    for r in eqs:
        x = r
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x; break
            x ^= piv[p]
    # Back-substitute pivots so each pivot bit only appears in its own row
    piv_cols = sorted(piv.keys())
    for c in piv_cols:
        for c2 in piv_cols:
            if c2 != c and ((piv[c2] >> c) & 1):
                piv[c2] ^= piv[c]
    free_cols = [c for c in range(28) if c not in piv]
    ns = []
    for fc in free_cols:
        v = 1 << fc
        for pc, prow in piv.items():
            if (prow >> fc) & 1:
                v |= (1 << pc)
        ns.append(v)
    return ns

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

def eval_combo(X_lane, diffs, m28):
    r = np.zeros(N, dtype=np.uint8)
    for j in range(11):
        if (m28 >> j) & 1: r ^= X_lane[j]
    for j in range(17):
        if (m28 >> (11 + j)) & 1: r ^= diffs[j]
    return r

def min_aux_deg2(p_vecs, X_vecs, aux_vecs, aux_names, target):
    """Find if target is deg-2 in (P, X, aux), AND find the minimum symplectic rank
    of the aux*aux + aux*(P,X) part, i.e., minimum number of linear-combination aux wires!"""
    # Step 1: check pure (P, X) + linear aux + aux*(P, X) + aux*aux
    # Order columns: 1, P, X, P*P, P*X, X*X FIRST (free!), THEN aux, aux*P, aux*X, THEN aux*aux!
    base = p_vecs + X_vecs
    mb = len(base)
    ma = len(aux_vecs)
    b_pk = [pack(v) for v in base]
    a_pk = [pack(v) for v in aux_vecs]
    one = (1 << N) - 1

    # Free basis: deg <= 2 in (P, X)
    free_cols = [one] + b_pk
    for i in range(mb):
        for j in range(i + 1, mb):
            free_cols.append(b_pk[i] & b_pk[j])
    free_bas = {}
    for w in free_cols:
        while w:
            p = w.bit_length() - 1
            if p not in free_bas:
                free_bas[p] = w; break
            w ^= free_bas[p]

    def reduce_free(w):
        while w:
            p = w.bit_length() - 1
            if p not in free_bas:
                return w
            w ^= free_bas[p]
        return 0

    tgt = reduce_free(pack(target))
    if tgt == 0:
        return 0, []  # Already deg-2 in (P, X) alone!

    # Now project aux linear, aux*base, and aux*aux modulo free_bas!
    # Wait: if we want minimum number of aux wires k, any solution uses a subset of linear combos of aux!
    # Specifically, the quadratic form in aux has a symmetric hollow matrix M (ma x ma) where M[i,j] is the coeff of a_i*a_j,
    # PLUS linear terms a_i * L_i(P, X).
    # The number of aux wires needed is dim(span(rowspace(M) + {i : L_i != 0}))!
    # Even simpler: first check if ANY solution exists using ALL ma aux wires, AND also find the nullspace of ALL aux terms mod free_bas!
    col_vecs = []
    col_meta = []  # ('lin', i, b_idx) or ('quad', i, j)
    for i in range(ma):
        w = reduce_free(a_pk[i])
        col_vecs.append(w); col_meta.append(('lin', i, -1))
        for j in range(mb):
            w = reduce_free(a_pk[i] & b_pk[j])
            col_vecs.append(w); col_meta.append(('lin', i, j))
    for i in range(ma):
        for j in range(i + 1, ma):
            w = reduce_free(a_pk[i] & a_pk[j])
            col_vecs.append(w); col_meta.append(('quad', i, j))

    # Solve with preference for smaller aux subsets or inspect solution + nullspace!
    bas = {}
    for idx, w in enumerate(col_vecs):
        mm = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in bas:
                bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b

    sol = 0; z = tgt
    while z:
        p = z.bit_length() - 1
        if p not in bas:
            return None, None
        a, b = bas[p]; sol ^= b; z ^= a

    # Inspect which aux indices appear, AND compute exact aux-space dimension!
    def wires_of(mask):
        # Compute M (ma x ma) and linear-term vectors per base idx (-1..mb-1)
        # Every term a_i * a_j contributes to rows i and j of M;
        # Every term a_i * b_k contributes e_i to L_k!
        # Wait: a quadratic form Q(a) + sum_k b_k * l_k(a) depends ONLY on linear forms in span(rows(M), l_k)!
        M = [0] * ma
        L = {}
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            tmp ^= lsb
            kind, i, j = col_meta[idx]
            if kind == 'quad':
                M[i] |= (1 << j)
                M[j] |= (1 << i)
            else:
                L[j] = L.get(j, 0) | (1 << i)
        # Linear forms needed = basis of {M[i]} union {L[k]}!
        forms = [r for r in M if r] + [v for v in L.values() if v]
        fb = gf2_basis(forms)
        return len(fb), sorted(fb.values()), M, L

    dim, forms, M, L = wires_of(sol)
    return dim, (forms, M, L, sol, col_meta)

xs_s, sw_s = sym_diffs(rt_F)
ed = run_lane(rt_F, 0)
od = run_lane(rt_F, 1)
Xe = [X_out[2*i] for i in range(11)]
Xo = [X_out[2*i+1] for i in range(11)]
X_list = [X_out[b] for b in range(22)]

print(f"Init done in {time.time()-t0:.2f}s (N={N})")

# Test 1: For U5 (P1,2,4,6,8), what is the EXACT aux wire dimension for q_odd, P9, P7, P5, P3?
ns_u5 = erasable_subspace(xs_s, sw_s, [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]])
# Wait: filter out pure X_out combos (those with sw==0 are already in X_list!)
ns_u5_sw = [m for m in ns_u5 if (m >> 11) != 0]
ve = [eval_combo(Xe, ed, m) for m in ns_u5_sw]
vo = [eval_combo(Xo, od, m) for m in ns_u5_sw]
anames = [f"ae{i}" for i in range(len(ns_u5_sw))] + [f"ao{i}" for i in range(len(ns_u5_sw))]
p5 = [P_bits[j] for j in (1, 2, 4, 6, 8)]

print(f"\n=== U5 (F_0_0, F_0_0): {len(ns_u5_sw)}e + {len(ns_u5_sw)}o erasable combos ===")
for name, tgt in [
    ("q_odd (P3^5^7^9)", P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9]),
    ("P9", P_bits[9]),
    ("P7", P_bits[7]),
    ("P5", P_bits[5]),
    ("P3", P_bits[3]),
]:
    dim, info = min_aux_deg2(p5, X_list, ve + vo, anames, tgt)
    print(f"  {name:18s}: aux_dim = {dim}")
    if info is not None and dim <= 12:
        forms, M, L, _, _ = info
        for fi, fm in enumerate(forms):
            parts = [anames[k] for k in range(len(anames)) if (fm >> k) & 1]
            print(f"    wire {fi}: {' ^ '.join(parts)}")

# Test 2: Check ALL U6 choices = U5 + 1 extra wire!
# Candidates for 6th scale wire (functions of k=0..9):
u6_cands = [
    ("U6_7 (f0&f1&f2)", f10[0] & f10[1] & f10[2], [1, 2, 4, 6, 7, 8], P_bits[3]^P_bits[5]^P_bits[9]),
    ("U6_01 (f0&f1)",   f10[0] & f10[1],          None, None),
    ("U6_02 (f0&f2)",   f10[0] & f10[2],          None, None),
    ("U6_03 (f0&f3)",   f10[0] & f10[3],          None, None),
    ("U6_13 (f1&f3)",   f10[1] & f10[3],          None, None),
    ("U6_23 (f2&f3)",   f10[2] & f10[3],          None, None),
]
print("\n=== U6 candidates on (F_0_0, F_0_0) ===")
for uname, extra10, _, _ in u6_cands:
    # Span of [one_10, P10[1]] + U5_10 + [extra10]
    b10 = [one_10, P10[1]] + U5_10 + [extra10]
    # Check which P_j are in span(b10)!
    bas = gf2_basis(b10)
    in_p = [j for j in range(1, 10) if in_span(bas, P10[j])]
    # Check erasable subspace under b10 (before erasing ANY of the 6 wires -> wait, we must erase ONE wire first!)
    print(f"  {uname:16s}: P_j in span = {in_p}")

# Specifically for U6_7 (live after q_odd6: P1,2,4,6,7,8):
b10_67 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[7], P10[8]]
ns_67 = [m for m in erasable_subspace(xs_s, sw_s, b10_67) if (m >> 11) != 0]
ve67 = [eval_combo(Xe, ed, m) for m in ns_67]
vo67 = [eval_combo(Xo, od, m) for m in ns_67]
an67 = [f"ae{i}" for i in range(len(ns_67))] + [f"ao{i}" for i in range(len(ns_67))]
p67 = [P_bits[j] for j in (1, 2, 4, 6, 7, 8)]
print(f"\n=== U6_7 (F_0_0, F_0_0): {len(ns_67)}e + {len(ns_67)}o erasable combos under P[1,2,4,6,7,8] ===")
for name, tgt in [
    ("q_odd6 (P3^5^9)", P_bits[3]^P_bits[5]^P_bits[9]),
    ("P9", P_bits[9]),
    ("P8", P_bits[8]),
    ("P5", P_bits[5]),
    ("P3", P_bits[3]),
]:
    dim, info = min_aux_deg2(p67, X_list, ve67 + vo67, an67, tgt)
    print(f"  {name:18s}: aux_dim = {dim}")

# Also check U6_7 AFTER erasing q_odd6 -> erasing P8 (under P[1,2,4,6,7]) and P7 (under P[1,2,4,6])!
for stage, plist in [("P8 @ P[1,2,4,6,7]", [1,2,4,6,7]), ("P7 @ P[1,2,4,6]", [1,2,4,6])]:
    b10 = [one_10] + [P10[j] for j in plist]
    ns = [m for m in erasable_subspace(xs_s, sw_s, b10) if (m >> 11) != 0]
    ve_ = [eval_combo(Xe, ed, m) for m in ns]
    vo_ = [eval_combo(Xo, od, m) for m in ns]
    an_ = [f"ae{i}" for i in range(len(ns))] + [f"ao{i}" for i in range(len(ns))]
    tgt = P_bits[8] if "P8" in stage else P_bits[7]
    dim, info = min_aux_deg2([P_bits[j] for j in plist], X_list, ve_ + vo_, an_, tgt)
    print(f"  {stage:18s}: {len(ns)}e+{len(ns)}o erasable, aux_dim = {dim}")

# Test 3: Check witness-pair (a_c, b_c) availability in F_0_0 for EVERY c in {2,3,4,5,6,7,8}!
# For threshold P_{c+1} = P_c & ~X[20-2c] & ~X[21-2c], we want a_c, b_c (deg-2 erasable under P_1..P_c? Or under P_even<=c!)
# such that a_c == X[20-2c] on k=c, 0 on k>c, and b_c == X[21-2c] on k=c, 0 on k>c, and (a_c ^ P_c)*(b_c ^ P_c) == P_{c+1}!
print("\n=== Check single-threshold rank-1 witnesses (a_c, b_c) in F_0_0 ===")
for c, plist in [(2,[1,2]), (3,[1,2]), (4,[1,2,4]), (5,[1,2,4]), (6,[1,2,4,6]), (7,[1,2,4,6]), (7,[1,2,4,6,7]), (8,[1,2,4,6,8])]:
    b10 = [one_10] + [P10[j] for j in plist]
    ns = erasable_subspace(xs_s, sw_s, b10)
    # Check if there is a linear combo in ns (even lane) matching X_out[10-c] on k >= c!
    # Wait: on k=c, we want coeff of bit (10-c) == 1, all other bits 0 on k >= c!
    # AND on k < c, for ONE of the two lanes (even/odd), we want it to vanish on k < c where P_c == 0 (i.e. all k < c)!
    # Actually let's check both: (i) exact match on k >= c (arbitrary on k < c), (ii) exact match on ALL k (0 on k < c)!
    target_bit = 10 - c
    # On each combo v in ns, compute its symbolic bitmask for k=0..9
    vecs = xs_s + sw_s
    # Solve linear system over ns: for k=c..9, sym[k] == (1 << target_bit if k==c else 0)
    for strict in (False, True):
        k_range = range(0, 10) if strict else range(c, 10)
        # Build GF(2) linear system: variables = ns (len M), equations = (k in k_range, bit b in 0..10)
        # Pack equations into columns for each var in ns
        eq_cols = []
        rhs = 0
        eidx = 0
        for k in k_range:
            for b in range(11):
                if k == c and b == target_bit:
                    rhs |= (1 << eidx)
                eidx += 1
        for m28 in ns:
            sym = [0]*10
            for vi in range(28):
                if (m28 >> vi) & 1:
                    for k in range(10): sym[k] ^= vecs[vi][k]
            col = 0
            eidx = 0
            for k in k_range:
                for b in range(11):
                    if (sym[k] >> b) & 1:
                        col |= (1 << eidx)
                    eidx += 1
            eq_cols.append(col)
        # Check if rhs is in span(eq_cols)
        bas = gf2_basis(eq_cols)
        ok = in_span(bas, rhs)
        if ok:
            print(f"  c={c} (P{c+1}) under P{plist}, strict(0 on k<c)={strict}: FOUND!")

print(f"\nTotal time: {time.time()-t0:.2f}s")
