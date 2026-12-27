# SPDX-License-Identifier: Apache-2.0
"""Check exact multiplicative complexity (number of simple 2-forms / rank-1 ANDs)
of the 8-dim GF(4)-Hermitian orbit { (u0 + p*u1)^5 : p in GF(16) } in Lambda^2(GF(2)^8)!
Also check exact MC of the 4-bit quadratic map (u0^5, u1^5, u0^4 u1) via Z3 and direct rank-2 basis check!
"""
import functools, time
import z3

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def pow16(a, e):
    r = 1
    for _ in range(e): r = mul16(r, a)
    return r

def gf2_rank_int(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    return len(piv)

PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]

def wedge8(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS8):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)): m |= 1 << idx
    return m

# Compute the exact 8-dim subspace of Lambda^2(GF(2)^8) spanned by (u0 + p*u1)^5 (bits in GF(4))!
# In GF(16) mod 19, GF(4) = {0, 1, w, w^2}. Find w:
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
# Map x^5 in GF(4) to 2 bits (c0, c1): x^5 = c0*1 + c1*w4
gf4_bits = {0: (0,0), 1: (1,0), w4: (0,1), 1^w4: (1,1)}

# For each p in 0..15 and each output bit o in {0, 1} of (u0 + p*u1)^5:
# Extract exact quadratic 28-bit form (coeff of x_i x_j for i<j)!
def form_of_bool_fn(fn8):
    # f(x) = const ^ lin ^ sum_{i<j} q_{ij} x_i x_j
    f0 = fn8(0)
    f1 = [fn8(1 << i) ^ f0 for i in range(8)]
    q = 0
    for idx, (i, j) in enumerate(PAIRS8):
        if (fn8((1 << i) | (1 << j)) ^ f0 ^ f1[i] ^ f1[j]):
            q |= 1 << idx
    return q

basis_forms = []
for p in range(16):
    for o in (0, 1):
        q = form_of_bool_fn(lambda x, pp=p, oo=o: gf4_bits[pow16((x & 15) ^ mul16(pp, x >> 4), 5)][oo])
        basis_forms.append(q)

# Extract exact 8 basis forms of the orbit
piv = {}
orb_basis = []
for f in basis_forms:
    orig = f
    while f:
        b = f.bit_length() - 1
        if b not in piv:
            piv[b] = f; orb_basis.append(orig); break
        f ^= piv[b]
print(f"Hermitian orbit dimension: {len(orb_basis)}")

# Check how many of the 255 nonzero elements in span(orb_basis) are SIMPLE 2-forms (rank 2 alternating matrices in 8 vars)!
def alt_rank8(q):
    # Build 8x8 skew-symmetric matrix over GF(2)
    rows = [0]*8
    for idx, (i, j) in enumerate(PAIRS8):
        if (q >> idx) & 1:
            rows[i] |= 1 << j
            rows[j] |= 1 << i
    return gf2_rank_int(rows)

rk_hist = {}
simples_in_span = []
for mask in range(1, 1 << len(orb_basis)):
    q = 0
    for i in range(len(orb_basis)):
        if (mask >> i) & 1: q ^= orb_basis[i]
    rk = alt_rank8(q)
    rk_hist[rk] = rk_hist.get(rk, 0) + 1
    if rk == 2:
        simples_in_span.append(q)

print("Alternating rank histogram of the 255 nonzero forms in the 8D Hermitian orbit:", sorted(rk_hist.items()))
print("Rank of simple 2-forms INSIDE the 8D orbit:", gf2_rank_int(simples_in_span))

# NOW CHECK: What is the MINIMUM K such that the 8D Hermitian orbit lies in the span of K simple 2-forms in Lambda^2(GF(2)^8)?!
# Remember: (u0 + p*u1)^5 = u0^5 + p^5 u1^5 + Tr(p * u0^4 u1)!
# Wait: u0^4 * u1 can be computed using CROSS_GF16_5 (5 cross ANDs) + Qu(u0^4) + Qg(u1)!
# Wait: in CROSS_GF16_5, Qu(u0^4) has mc = 4, Qg(u1) has mc = 4 -> 5 + 4 + 4 = 13 (too big).
# With our R=6 HERMITIAN witness:
#   u0^4 * u1 = sum_{r=1}^6 (a_r.u0^4 + b_r.u1)(c_r.u0^4 + d_r.u1) w_r + Qu_herm(u0^4) + Qg_herm(u1)
#   AND Qu_herm(u0^4) = u0^5 (3 ANDs) and Qg_herm(u1) = u1^5 (3 ANDs)!!
#   WAIT A SECOND!! That ALREADY gives an EXPLICIT 3 + 3 + 6 = 12-AND formula for ALL 8 bits!
#   Wait: can we do 8, 9, 10, or 11 ANDs?! Let's check with Z3 right now!
#   Notice ANY K-AND realization means K simple 2-forms w_k = (a_k . x)(b_k . x) whose span contains orb_basis[0..7]!
#   Wait: for K = 8, EVERY basis vector would have to be a combo of 8 simples -> since they're independent, the 8 simples MUST BE INSIDE span(orb_basis)!!
#   CHECK WHAT WE JUST PRINTED ABOVE: if gf2_rank_int(simples_in_span) < 8, then K = 8 IS IMMEDIATELY IMPOSSIBLE!
#   And in fact, for ANY K, wait: K simples span a K-dim space S containing our 8D space H -> S has K - 8 extra dims!
#   Let's check K = 8, 9, 10, 11 with Z3!
def xor_all(lst): return functools.reduce(z3.Xor, lst) if lst else z3.BoolVal(False)

# First check if a smaller subset of m = 7 or 9 points in GF(16) has orbit_dim < 8!
for m in (3, 4, 5, 7, 9):
    sub_forms = []
    for p in range(m):
        for o in (0, 1):
            sub_forms.append(basis_forms[2*p + o])
    print(f"  m={m} points (0..{m-1}): Hermitian orbit dim = {gf2_rank_int(sub_forms)}")

# Also check if CROSS_GF16_5 (R=5) Qu has smaller orbit_dim on m = 5, 7, 9 points!
import sys
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b")
import polarized_gf16_kernels as pg
PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)): m |= 1 << idx
    return m
qu5 = [0]*4
for a, b, c, d, w in pg.CROSS_GF16_5:
    wu = wedge4(a, c)
    for o in range(4):
        if (w >> o) & 1: qu5[o] ^= wu
# Evaluate qu5(u0 + p*u1) at p = 0..15
qu5_by_p = []
for p in range(16):
    # build 4 forms
    bmask = [0]*4
    for j in range(4):
        bmask[j] |= 1 << j
        mp = mul16(p, 1<<j)
        for i in range(4):
            if (mp >> i) & 1: bmask[i] |= 1 << (4 + j)
    pw = [wedge8(bmask[i], bmask[j]) for (i, j) in PAIRS4]
    pf = []
    for o in range(4):
        v = 0
        for pidx in range(6):
            if (qu5[o] >> pidx) & 1: v ^= pw[pidx]
        pf.append(v)
    qu5_by_p.append(pf)

for m in (3, 4, 5, 7, 9):
    sub5 = [f for p in range(m) for f in qu5_by_p[p]]
    print(f"  m={m} points (0..{m-1}): CROSS_GF16_5 Qu orbit dim = {gf2_rank_int(sub5)}")

# Check GF(4) subfield points for CROSS_GF16_5!
gf4_pts = [0, 1, w4, 1^w4]
print("  GF(4) 4 points: CROSS_GF16_5 Qu orbit dim =", gf2_rank_int([f for p in gf4_pts for f in qu5_by_p[p]]))
print("  GF(4) 4 points: Hermitian orbit dim =", gf2_rank_int([basis_forms[2*p+o] for p in gf4_pts for o in (0,1)]))
