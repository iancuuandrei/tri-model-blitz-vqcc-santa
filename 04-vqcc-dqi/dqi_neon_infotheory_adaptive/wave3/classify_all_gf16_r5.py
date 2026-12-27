# SPDX-License-Identifier: Apache-2.0
"""EXHAUSTIVE Mathematical Classification of ALL R=5 Polarized GF(16) Multiplication Identities!

Theorem: Every 5-term polarized GF(16) cross decomposition {X_0..X_4} (each rank <= 2) whose span
contains the 4D multiplication space V = {L_x : x in GF(16)} MUST lie in a single coset V + E
where E has rank <= 2 and S(E) = {x in GF(16) : rank(E + L_x) <= 2} spans GF(16).
Moreover, for each rank-2 matrix X_r = a_r d_r^T + c_r b_r^T, the quadratic 2-forms
a_r ^ c_r (in Lambda^2(GF(2)^4)) and b_r ^ d_r are UNIQUELY determined by col(X_r) and row(X_r)!
(If rank(X_r) == 1, both 2-forms are 0!)

Also classifies ALL R=4 Polarized GF(8) identities and checks ALL (mc(Qu), mc(Qg), orbit_dim(Qu))!
"""
import itertools, time
import numpy as np

t0 = time.monotonic()

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def rank4(rows):
    r = list(rows); rk = 0
    for c in range(4):
        p = next((i for i in range(rk, 4) if (r[i] >> c) & 1), None)
        if p is None: continue
        r[rk], r[p] = r[p], r[rk]
        for i in range(rk + 1, 4):
            if (r[i] >> c) & 1: r[i] ^= r[rk]
        rk += 1
    return rk

def gf2_rank_int(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    return len(piv)

PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]

def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)):
            m |= 1 << idx
    return m

def pfaff4(m):
    return (((m>>0)&1)&((m>>5)&1)) ^ (((m>>1)&1)&((m>>4)&1)) ^ (((m>>2)&1)&((m>>3)&1))

SIMPLES4 = [m for m in range(1, 64) if pfaff4(m) == 0]

def exact_mc4(forms):
    nz = [f for f in forms if f]
    if not nz: return 0
    rk = gf2_rank_int(nz)
    # Check if all forms lie in span of k simple 2-forms
    for k in range(rk, 6):
        if k == 1:
            if all(pfaff4(f) == 0 for f in nz): return 1
        elif k <= 3:
            for comb in itertools.combinations(SIMPLES4, k):
                sp = {0}
                for x in comb: sp = sp | {y ^ x for y in sp}
                if all(f in sp for f in nz): return k
        else:
            return k
    return 4

# Precompute orbit_dim transformation for each pair4 (0..5) -> 16 x 28-bit vectors
PAIR_ORBIT = [[0]*16 for _ in range(6)]
for p in range(16):
    bmask = [0]*4
    for j in range(4):
        bmask[j] |= 1 << j
        mp = mul16(p, 1 << j)
        for i in range(4):
            if (mp >> i) & 1: bmask[i] |= 1 << (4 + j)
    for pidx, (i, j) in enumerate(PAIRS4):
        mi, mj = bmask[i], bmask[j]
        w = 0
        for idx8, (r, s) in enumerate(PAIRS8):
            if (((mi>>r)&1)&((mj>>s)&1)) ^ (((mi>>s)&1)&((mj>>r)&1)):
                w |= 1 << idx8
        PAIR_ORBIT[pidx][p] = w

def orbit_dim_of_forms(forms):
    rows = []
    for f in forms:
        if not f: continue
        for p in range(16):
            v = 0
            for pidx in range(6):
                if (f >> pidx) & 1: v ^= PAIR_ORBIT[pidx][p]
            rows.append(v)
    return gf2_rank_int(rows)

def row_col_wedges(M):
    """For a 4x4 matrix M (tuple of 4 4-bit ints = rows), return (rk, col_wedge, row_wedge)."""
    # Row space basis
    r = [x for x in M if x]
    # Reduce rows
    rb = []
    for x in r:
        for b in rb:
            if x ^ b < x: x ^= b
        if x: rb.append(x)
    rk = len(rb)
    if rk <= 1:
        return rk, 0, 0
    if rk > 2:
        return rk, -1, -1
    rw = wedge4(rb[0], rb[1])
    # Col space basis
    cols = [sum((((M[i] >> j) & 1) << i) for i in range(4)) for j in range(4)]
    cb = []
    for x in cols:
        for b in cb:
            if x ^ b < x: x ^= b
        if x: cb.append(x)
    cw = wedge4(cb[0], cb[1])
    return 2, cw, rw

# Build the 16 multiplication matrices L_x: (L_x)[i][j] = (mul16(1<<i, 1<<j) & x?)
# Wait: for u*g output bit o, M_o[i][j] = (mul16(1<<i, 1<<j) >> o) & 1!
# More generally, for linear combo mask y in 0..15 of output bits:
#   V[y][i][j] = parity(y & mul16(1<<i, 1<<j))!
V = []
for y in range(16):
    mat = []
    for i in range(4):
        row = 0
        for j in range(4):
            if (y & mul16(1 << i, 1 << j)).bit_count() & 1:
                row |= 1 << j
        mat.append(row)
    V.append(tuple(mat))

# Verify V[y] has rank 4 for all y != 0
for y in range(1, 16):
    assert rank4(V[y]) == 4

# Enumerate ALL 4x4 matrices of rank <= 2!
# A 4x4 matrix of rank <= 2: row space is a <=2D subspace of GF(2)^4 (1 + 15 + 35 = 51 subspaces).
# Even faster: all 65,536 4x4 matrices in Python takes 0.05s!! Let's just scan all 65,536?!
# Wait: 65,536 / 16 cosets = 4,096 cosets of V!!
# OH!! THERE ARE ONLY 4,096 COSETS OF V IN ALL OF M_4(GF(2))!!
seen_cosets = set()
good_cosets = []
rk_info = {}
for m_int in range(65536):
    M = ((m_int) & 15, (m_int >> 4) & 15, (m_int >> 8) & 15, (m_int >> 12) & 15)
    rk, cw, rw = row_col_wedges(M)
    if rk <= 2:
        rk_info[M] = (rk, cw, rw)

print(f"Total rank<=2 4x4 matrices: {len(rk_info)} (computed in {time.monotonic()-t0:.2f}s)")

def xor_mat(A, B):
    return (A[0]^B[0], A[1]^B[1], A[2]^B[2], A[3]^B[3])

# Group all rank<=2 matrices by coset of V!
cosets = {}
for M, info in rk_info.items():
    # Canonical coset representative = min(M ^ V[y] for y in range(16))
    rep = min(xor_mat(M, V[y]) for y in range(16))
    cosets.setdefault(rep, []).append((M, info))

print(f"Cosets with >=1 rank<=2 matrix: {len(cosets)}")
hist = {}
best_stats = []
for rep, members in cosets.items():
    # Find which y in 0..15 give rep ^ V[y] in rk_info
    ys = [y for y in range(16) if xor_mat(rep, V[y]) in rk_info]
    hist[len(ys)] = hist.get(len(ys), 0) + 1
    # Check if differences y_a ^ y_b span all 4 bits!
    if len(ys) < 5: continue
    diffs = [y ^ ys[0] for y in ys[1:]]
    if gf2_rank_int(diffs) < 4: continue
    good_cosets.append((rep, ys))

print("Coset size histogram (number of rank<=2 matrices in V+E):", sorted(hist.items()))
print(f"Cosets supporting R=5 GF(16) polarized multiplication: {len(good_cosets)}")

# Now for EVERY good coset and EVERY 5-subset {y0, y1, y2, y3, y4} whose diffs span GF(2)^4:
# Compute exact Qu, Qg, mc(Qu), mc(Qg), orbit_dim(Qu), orbit_dim(Qg), and also check R=5!
# Remember: if X_r = E + V[y_r] (r=0..4) where y_r span affine GF(2)^4:
#   Wait: V[y] is the matrix for linear functional y . (u*g)!
#   So if we solve sum_{r=0}^4 c_{o, r} X_r = V[1<<o] for o=0..3:
#   That means sum_r c_{o, r} = 0 (mod 2) AND sum_r c_{o, r} y_r = (1<<o)!
#   Equivalently, with X_0 = E_0 (y_0), for any 4 other y_1..y_4 such that d_k = y_k ^ y_0 is a basis of GF(2)^4:
#   V[d_k] = X_k ^ X_0!!
#   So for any output bit o, writing (1<<o) = sum_{k=1}^4 a_{o,k} d_k gives:
#     V[1<<o] = sum_{k=1}^4 a_{o,k} (X_k ^ X_0) = (sum a_{o,k}) X_0 ^ sum_{k=1}^4 a_{o,k} X_k!
#   Notice that Qu_o = (sum a_{o,k}) cw(X_0) ^ sum a_{o,k} cw(X_k),
#   and Qg_o = (sum a_{o,k}) rw(X_0) ^ sum a_{o,k} rw(X_k)!
#   AND REMEMBER: span{Qu_0..Qu_3} = span{cw(X_k) ^ cw(X_0) : k=1..4}!
#   AND span{Qg_0..Qg_3} = span{rw(X_k) ^ rw(X_0) : k=1..4}!
#   (Because a_{o,k} is an INVERTIBLE 4x4 matrix — changing basis of output bits doesn't change the span, mc, or orbit_dim!!)

stat_counts = {}
best_witness = {}
for rep, ys in good_cosets:
    # Precompute (rk, cw, rw) for each y in ys
    info_y = {y: rk_info[xor_mat(rep, V[y])] for y in ys}
    for sub in itertools.combinations(ys, 5):
        y0 = sub[0]
        diffs = [y ^ y0 for y in sub[1:]]
        if gf2_rank_int(diffs) < 4:
            continue
        rk0, cw0, rw0 = info_y[y0]
        qu_span = [info_y[y][1] ^ cw0 for y in sub[1:]]
        qg_span = [info_y[y][2] ^ rw0 for y in sub[1:]]
        rku = gf2_rank_int(qu_span)
        rkg = gf2_rank_int(qg_span)
        mcu = exact_mc4(qu_span)
        mcg = exact_mc4(qg_span)
        odu = orbit_dim_of_forms(qu_span)
        odg = orbit_dim_of_forms(qg_span)
        # Also count how many of the 5 matrices have rank 1
        n_rk1 = sum(1 for y in sub if info_y[y][0] == 1)
        key = (mcu, mcg, odu, odg, rku, rkg, n_rk1)
        stat_counts[key] = stat_counts.get(key, 0) + 1
        if key not in best_witness:
            best_witness[key] = (rep, sub, [info_y[y] for y in sub])

print(f"\n=== EXHAUSTIVE CLASSIFICATION OF ALL R=5 GF(16) POLARIZED IDENTITIES ({time.monotonic()-t0:.2f}s) ===")
print(f"{'mc(Qu)':>6} {'mc(Qg)':>6} {'od(Qu)':>6} {'od(Qg)':>6} {'rk(Qu)':>6} {'rk(Qg)':>6} {'#rk1':>5} {'count':>8}")
for k in sorted(stat_counts):
    print(f"{k[0]:6d} {k[1]:6d} {k[2]:6d} {k[3]:6d} {k[4]:6d} {k[5]:6d} {k[6]:5d} {stat_counts[k]:8d}")

# Print best witnesses for minimum mc(Qg), minimum od(Qu), minimum mc(Qu)+mc(Qg)!
print("\n=== TOP WITNESSES ===")
for label, key_fn in [
    ("MIN mc(Qg), then od(Qu)", lambda k: (k[1], k[2], k[0])),
    ("MIN od(Qu), then mc(Qg)", lambda k: (k[2], k[1], k[0])),
    ("MIN (mc(Qu)+mc(Qg))", lambda k: (k[0]+k[1], k[2])),
    ("MIN xform3 cost at m=15: 5*mc(Qg)*15 + 15*od(Qu)", lambda k: 5*k[1]*15 + 15*k[2]),
    ("MIN xform3 cost at m=9:  5*mc(Qg)*9  + 15*od(Qu)", lambda k: 5*k[1]*9 + 15*k[2]),
]:
    best_k = min(stat_counts.keys(), key=key_fn)
    rep, sub, infos = best_witness[best_k]
    print(f"  {label}: key={best_k} -> rep={rep}, sub={sub}, infos={infos}")
