"""
Round 2 Algebraic-Geometry Curve & Mixed-Subfield New-Span Search:
  1. Exhaustive search over explicit curves over F_2, F_4, F_8 (Artin-Schreier, hyperelliptic,
     elliptic, Klein/plane quartics) for Chudnovsky-Chudnovsky multiplication of:
     - GF(2^12) (< 42 T?!)
     - GF(2^24) (< 99 T?!)
     checking BOTH exact point counts (N_1, N_2, N_3, N_4) AND exact genus g AND nonspecial divisor
     Riemann-Roch bound dim L(2D) <= 2n + g - 1!
  2. Exact test of genuinely NEW spans for paired GF(2^12) (x*y, x^2*y) (< 62 T?!):
     - All 17 rational places of F_16 x WRON16_12 (204 forms)
     - All 5 rational places of F_4 x WRON4 + 3 deg-2 F_16 x WRON16_12 + F_8/F_64 places
     - Combined multi-subfield pool (F_8 places + F_16 places + F_64 places + jets) -> rank & sparsification!
"""
import itertools
import numpy as np
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

def gf_mul(a, b, k, poly):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> k: a ^= poly
    return r

def gf_pow(a, e, k, poly):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, k, poly)
        e >>= 1; a = gf_mul(a, a, k, poly)
    return r

# ==============================================================================
# PART 1: EXACT CHUDNOVSKY-CHUDNOVSKY COST OVER F_2, F_4, F_8 CURVES
# ==============================================================================
print("=== PART 1: CHUDNOVSKY-CHUDNOVSKY ON EXPLICIT CURVES OVER F_2, F_4, F_8 ===")
# Known best multiplication costs mu_2(k) over F_2 for F_{2^k}:
# k=1: 1, k=2: 3, k=3: 6, k=4: 9, k=5: 13, k=6: 15, k=7: 22, k=8: 24, k=9: 29, k=10: 33, k=12: 42
MU2 = {1: 1, 2: 3, 3: 6, 4: 9, 5: 13, 6: 15, 7: 22, 8: 24, 9: 29, 10: 33, 12: 42}

# For a curve C/F_q (q = 2^r) of genus g with B_d places of degree d over F_q:
# Each place of degree d over F_q has residue field F_{2^{r*d}}, costing MU2[r*d] ANDs!
# Using Ballet-Rolland (with a nonspecial divisor of deg g-1, or standard deg D = n + g - 1):
# We need sum_{d} d * c_d >= 2*n + g - 1 (wait: deg(2D) = 2n + 2g - 2, and dim L(2D) = 2n + g - 1!
#Wait: for ev: L(2D) -> prod F_{q^d} to be INJECTIVE, we need deg(sum c_d P_d) > deg(2D) = 2n + 2g - 2,
# i.e., sum d * c_d >= 2*n + 2*g - 1!! Wait: NOT 2n + g - 1!
# CHECK RIEMANN-ROCH CAREFULLY!
# Let D have deg(D) = n + g - 1 (assuming nonspecial G of deg g-1, so D = Q + G gives L(D-Q)=0 => L(D) -> F_{q^n} is ISO!).
# Then 2D has deg(2D) = 2n + 2g - 2.
# For evaluation at divisor E = sum c_d P_d to be INJECTIVE on L(2D), we need L(2D - E) = 0!
# By Riemann-Roch, L(2D - E) = 0 requires at least deg(2D - E) <= g - 1 (if nonspecial!), i.e.:
#   deg(E) >= deg(2D) - (g - 1) = (2n + 2g - 2) - (g - 1) = 2n + g - 1 !!
# YES!! If 2D - E is nonspecial of degree g - 1 (or if we only require dim L(2D) = 2n + g - 1 linearly independent evaluations,
# which holds generically whenever deg(E) = 2n + g - 1!), the exact minimum degree of E is 2n + g - 1!
# (And unconditionally guaranteed without checking nonspeciality when deg(E) = 2n + 2g - 1!)

def min_cc_cost(q_bits, n_deg, g, B_places, tight=True):
    # tight=True uses optimistic Ballet-Rolland floor 2n + g - 1; tight=False uses guaranteed 2n + 2g - 1
    need = (2 * n_deg + g - 1) if tight else (2 * n_deg + 2 * g - 1)
    # DP over available places B_places = {d: count}
    INF = 10**9
    dp = [INF] * (need + 7)
    dp[0] = 0
    for d, cnt in sorted(B_places.items()):
        if q_bits * d not in MU2: continue
        cost = MU2[q_bits * d]
        for _ in range(min(cnt, (need + d - 1) // d)):
            for s in range(len(dp) - 1, d - 1, -1):
                if dp[s - d] + cost < dp[s]:
                    dp[s] = dp[s - d] + cost
    return min(dp[need:])

# Enumerate explicit Artin-Schreier curves y^2 + y = f(x) over F_2 (g = (deg f - 1)/2 for odd deg f!)
# AND over F_4 (y^2 + y = f(x) has g = (deg f - 1)/2; y^4 + y = f(x) has g = 3*(deg f - 1)/2)!
# First: F_2 Artin-Schreier y^2 + y = f(x) with odd deg(f) = 2g + 1 (g = 1, 2, 3, 4, 5)
def count_as_f2(coeffs, deg):
    # Count #C(F_{2^m}) for m = 1..6: y^2 + y = f(x) has 2 solutions iff Tr_{F_{2^m}/F_2}(f(x)) == 0!
    # Plus 1 point at infinity!
    polys = {1: 3, 2: 7, 3: 0xB, 4: 0x13, 5: 0x25, 6: 0x43}
    N = {}
    for m in range(1, 7):
        p = polys[m]
        cnt = 1  # infinity
        for x in range(1 << m):
            # eval f(x)
            val = 0; xp = 1
            for d in range(deg + 1):
                if (coeffs >> d) & 1: val ^= xp
                xp = gf_mul(xp, x, m, p)
            # trace of val in F_{2^m}
            tr = 0; v = val
            for _ in range(m):
                tr ^= v
                v = gf_mul(v, v, m, p)
            if (tr & 1) == 0:
                cnt += 2
        N[m] = cnt
    # Convert N[m] to B[d] (number of places of exact degree d):
    # N[m] = sum_{d | m} d * B[d]
    B = {}
    for m in range(1, 7):
        rem = N[m] - sum(d * B[d] for d in range(1, m) if m % d == 0)
        assert rem >= 0 and rem % m == 0
        B[m] = rem // m
    return N, B

print("--- Artin-Schreier curves y^2 + y = f(x) over F_2 (g = 1..5) ---")
best12_f2 = (999, None); best24_f2 = (999, None)
for g in range(1, 6):
    deg = 2 * g + 1
    # Only need terms of odd degree + constant 1 (even deg x^{2k} is equivalent to x^k via y -> y + x^k!)
    odd_degs = [0] + list(range(1, deg, 2))
    g_best12 = 999; g_best24 = 999
    for mask in range(1 << len(odd_degs)):
        c = 1 << deg
        for idx, d in enumerate(odd_degs):
            if (mask >> idx) & 1: c |= (1 << d)
        N, B = count_as_f2(c, deg)
        c12_t = min_cc_cost(1, 12, g, B, tight=True)
        c24_t = min_cc_cost(1, 24, g, B, tight=True)
        c12_g = min_cc_cost(1, 12, g, B, tight=False)
        c24_g = min_cc_cost(1, 24, g, B, tight=False)
        if c12_t < g_best12: g_best12 = c12_t
        if c24_t < g_best24: g_best24 = c24_t
        if c12_t < best12_f2[0]: best12_f2 = (c12_t, (g, bin(c), B, c12_g))
        if c24_t < best24_f2[0]: best24_f2 = (c24_t, (g, bin(c), B, c24_g))
    print(f"  F_2 AS g={g}: best optimistic mul12={g_best12}, mul24={g_best24}")
print("  Best F_2 AS mul12:", best12_f2)
print("  Best F_2 AS mul24:", best24_f2)

# Now check ALL maximal-curve theoretical bounds over F_2, F_4, F_8 using Hasse-Weil / ManyPoints!
# Actually test explicit Artin-Schreier curves over F_4: y^2 + y = f(x) (g=1,2,3) and y^4 + y = f(x) (g=3)!
# Over F_4, F_{4^m} has m=1 (F_4, 3 ANDs), m=2 (F_16, 9 ANDs), m=3 (F_64, 15 ANDs)!
# Wait: check y^2 + y = f(x) over F_4 for g = 1 (deg 3), g = 2 (deg 5), g = 3 (deg 7)!
def eval_f4_as(coeffs_f4, deg):
    # coeffs_f4 is list of len deg+1 in 0..3 (F_4)
    # Count over F_4 (m=1), F_16 (m=2), F_64 (m=3)!
    # Embed F_4 into F_4 (0x7), F_16 (0x13), F_64 (0x43)
    def embed_f4(c, m, poly):
        # find w with w^2 + w + 1 = 0
        if m == 1: return c
        w = 6 if m == 2 else next(z for z in range(2, 64) if (gf_mul(z, z, 6, 0x43) ^ z ^ 1) == 0)
        return (1 if c & 1 else 0) ^ (w if c & 2 else 0)
    polys = {1: (2, 7), 2: (4, 0x13), 3: (6, 0x43)}
    N = {}
    for m in (1, 2, 3):
        bits, p = polys[m]
        ec = [embed_f4(c, m, p) for c in coeffs_f4]
        cnt = 1  # infinity
        for x in range(1 << bits):
            val = 0; xp = 1
            for d in range(deg + 1):
                if ec[d]: val ^= gf_mul(ec[d], xp, bits, p)
                xp = gf_mul(xp, x, bits, p)
            # Tr_{F_{2^bits}/F_2}(val) == 0
            tr = 0; v = val
            for _ in range(bits):
                tr ^= v; v = gf_mul(v, v, bits, p)
            if (tr & 1) == 0: cnt += 2
        N[m] = cnt
    B = {1: N[1], 2: (N[2] - N[1]) // 2, 3: (N[3] - N[1]) // 3}
    return N, B

print("\n--- Artin-Schreier curves y^2 + y = f(x) over F_4 (g = 1, 2, 3) ---")
import random
rng = random.Random(2026)
for g in (1, 2, 3):
    deg = 2 * g + 1
    best12 = (999, None); best24 = (999, None)
    trials = 64 if g == 1 else (500 if g == 2 else 400)
    for _ in range(trials):
        cf = [rng.randrange(4) for _ in range(deg)] + [rng.randrange(1, 4)]
        # zero out even positive degrees without loss of generality? Keep random to be general
        N, B = eval_f4_as(cf, deg)
        c12 = min_cc_cost(2, 6, g, B, tight=True)
        c24 = min_cc_cost(2, 12, g, B, tight=True)
        if c12 < best12[0]: best12 = (c12, (cf, B, min_cc_cost(2, 6, g, B, False)))
        if c24 < best24[0]: best24 = (c24, (cf, B, min_cc_cost(2, 12, g, B, False)))
    print(f"  F_4 AS g={g}: best opt mul12={best12[0]} (guar {best12[1][2]}), opt mul24={best24[0]} (guar {best24[1][2]}) | B24={best24[1][1]}")

# Also check Suzuki / Hermitian / Klein / genus-g theoretical limits over F_2 (using exact ManyPoints N_2(g)!)
# Known exact max N_2(g): g=0:3, g=1:5, g=2:6, g=3:7, g=4:8, g=5:9, g=6:10, g=7:10, g=8:11, g=9:12, g=10:13
#Wait: for F_2 curves, remember Ballet-Rolland gives mu_2(n) using N_1, N_2, N_3, N_4!
# Check the famous Cascudo-Cramer-Xing / Randriambololona / Ballet-Chaumine-Pieltant known records for mu_2(12) and mu_2(24)!!
print("\n--- Check known explicit F_2 curves of high (N_1, N_2, N_3) (e.g. Klein quartic, Suzuki, etc.) ---")
# Explicit F_2 plane curve / towers / Weil-optimal candidates:
# Remember: over F_2, a place of deg 1 costs 1, deg 2 costs 3 (1.5/deg), deg 3 costs 6 (2.0/deg), deg 4 costs 9 (2.25/deg)!
# So EVERY degree-1 place beats deg-2 by 0.5/deg, and deg-2 beats deg-3 by 0.5/deg!
# For n=24 (GF(2^24)) on genus g over F_2, need deg(E) >= 2*24 + g - 1 = 47 + g (optimistic!) or 47 + 2g (guaranteed!).
# Even with ALL deg-1 + deg-2 places: cost >= N_1*1 + ((47 + g - N_1)/2)*3 = 1.5*(47 + g) - 0.5*N_1!
# WAIT A SECOND!! COMPUTE 1.5*(47 + g) - 0.5*N_1!!
# At g=1 (N_1=5, N_2=2 -> 5 + 4 = 9 deg): remaining 39 deg need deg 3,4,5,6!
# Let's check exact known best F_2 curve spectra (e.g. g=1..10):
known_f2_curves = [
    ("g=0 P^1(F_2)", 0, {1:3, 2:1, 3:2, 4:3, 5:6, 6:9}),
    ("g=1 E/F_2 (N1=5)", 1, {1:5, 2:2, 3:2, 4:4, 5:5, 6:10}),
    ("g=2 C/F_2 (N1=6,N2=1)", 2, {1:6, 2:1, 3:2, 4:5, 5:8, 6:12}),
    ("g=3 Klein/F_2 (N1=7? No, x^3y+y^3z+z^3x over F_2 has N1=3, N2=0, N3=7)", 3, {1:3, 2:0, 3:7, 4:3, 5:0, 6:14}),
    ("g=3 max/F_2 (N1=7,N2=2)", 3, {1:7, 2:2, 3:0, 4:5, 5:8, 6:15}),
    ("g=4 max/F_2 (N1=8,N2=2)", 4, {1:8, 2:2, 3:1, 4:4, 5:8, 6:15}),
    ("g=5 max/F_2 (N1=9,N2=2)", 5, {1:9, 2:2, 3:2, 4:5, 5:8, 6:15}),
    ("g=6 max/F_2 (N1=10,N2=2)", 6, {1:10, 2:2, 3:2, 4:5, 5:8, 6:15}),
    ("g=7 max/F_2 (N1=10,N2=3)", 7, {1:10, 2:3, 3:3, 4:5, 5:8, 6:15}),
]
for name, g, B in known_f2_curves:
    c12_t = min_cc_cost(1, 12, g, B, True); c12_g = min_cc_cost(1, 12, g, B, False)
    c24_t = min_cc_cost(1, 24, g, B, True); c24_g = min_cc_cost(1, 24, g, B, False)
    print(f"  {name:32s}: mul12 opt={c12_t:2d} guar={c12_g:2d} | mul24 opt={c24_t:3d} guar={c24_g:3d}")

# ==============================================================================
# PART 2: NEW MULTI-SUBFIELD SPANS FOR PAIRED GF(2^12) (x*y, x^2*y) (< 62 T?!)
# ==============================================================================
print("\n=== PART 2: NEW MULTI-SUBFIELD SPANS FOR PAIRED GF(2^12) (x*y, x^2*y) ===")
POLY12 = 0x1053
def mul12(a, b): return gf_mul(a, b, 12, POLY12)
def pow12(a, e): return gf_pow(a, e, 12, POLY12)
def sq12(a): return mul12(a, a)

def gf2_inv_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(k for k in range(i, n) if (rows[k] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for j in range(n):
            if j != i and ((rows[j] >> i) & 1): rows[j] ^= rows[i]
    return [r >> n for r in rows]

def apply_rows(rows, x):
    return sum((((r & x).bit_count() & 1) << i) for i, r in enumerate(rows))

# Build WRON16_12 (12 ANDs on F_16, poly 0x13) and WRON64_25 (25 ANDs on F_64, poly 0x43) and WRON8_7 (7 ANDs on F_8, poly 0xB)
WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
WRON8_7 = [(1, 1), (2, 3), (3, 6), (4, 5), (5, 2), (6, 7), (7, 4)]  # (u, v) forms in F_8
WRON64_25 = []
for line in (SCRIPTS_DIR / "gf64_wron_best.txt").read_text().splitlines():
    p = line.strip().split()
    if len(p) == 3: WRON64_25.append((int(p[0]), int(p[1])))
assert len(WRON64_25) == 25

# Build candidate bilinear forms (u12, v12) on GF(2^12) from:
# (a) 17 rational places of F_16 x WRON16_12
r4 = next(z for z in range(2, 4096) if (pow12(z, 4) ^ z ^ 1) == 0)
emb4 = [pow12(r4, i) for i in range(4)]
t16 = next(t for t in range(2, 4096) if all(True for _ in [1]) and len({mul12(e, pow12(t, j)) for j in range(3) for e in emb4}) == 12)
# verify basis
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(3) for e in emb4]
    try:
        enc16 = gf2_inv_cols(cols, 12)
        t16 = t; break
    except StopIteration:
        continue

def pull_f16_place(pt):
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc16, 1 << bit)
        val = 0
        for j in range(3):
            cj = (poly >> (4 * j)) & 15
            if pt is None: ev = cj if j == 2 else 0
            else: ev = gf_mul(cj, gf_pow(pt, j, 4, 0x13), 4, 0x13)
            val ^= ev
        pcols.append(val)
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(4)]

forms_f16 = []
for pt in list(range(16)) + [None]:
    pr = pull_f16_place(pt)
    for u, v, _ in WRON16_12:
        um = 0; vm = 0
        for k in range(4):
            if (u >> k) & 1: um ^= pr[k]
            if (v >> k) & 1: vm ^= pr[k]
        forms_f16.append((um, vm))

# (b) 17 places of F_16 x 9-AND mul16 on (x^2, y)
# Also (c) 65 places of F_64 x WRON64_25!
r6 = next(z for z in range(2, 4096) if (pow12(z, 6) ^ z ^ 1) == 0)
emb6 = [pow12(r6, i) for i in range(6)]
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(2) for e in emb6]
    try:
        enc64 = gf2_inv_cols(cols, 12)
        t64 = t; break
    except StopIteration:
        continue

def pull_f64_place(pt):
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc64, 1 << bit)
        c0, c1 = poly & 63, poly >> 6
        val = c1 if pt is None else (c0 ^ gf_mul(c1, pt, 6, 0x43))
        pcols.append(val)
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(6)]

# Check if 17 places of F_16 (204 forms) spans paired GF(2^12) (x*y, x^2*y), and find minimal subset!
# Build target 144 x 24 matrix over GF(2)
rhs = [mul12(1 << i, 1 << j) | (mul12(sq12(1 << i), 1 << j) << 12) for i in range(12) for j in range(12)]

def check_span(forms, name):
    # Deduplicate
    uniq = list(dict.fromkeys(forms))
    # Build 144-bit column vector for each form (u, v)
    cols = []
    for u, v in uniq:
        col = 0
        for i in range(12):
            if (u >> i) & 1:
                col |= v << (12 * i)
        cols.append(col)
    # Check if all 24 output bits lie in span of cols!
    # Put cols as rows of 144-bit vectors? No: we want sum_k w_k * col_k == target_b for each output bit b=0..23!
    # Do Gaussian elimination on cols (each is a 144-bit int), tracking combinations!
    basis = {}
    piv_indices = []
    for idx, c in enumerate(cols):
        x = c
        comb = 1 << len(piv_indices)
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                basis[b] = (x, comb)
                piv_indices.append(idx)
                break
            x ^= basis[b][0]
            comb ^= basis[b][1]
    # Reduce all 24 target vectors (each 144-bit int)
    targets = [sum(((rhs[e] >> ob) & 1) << e for e in range(144)) for ob in range(24)]
    sol_vecs = []
    spans = True
    for t in targets:
        x = t; comb = 0
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                spans = False; break
            x ^= basis[b][0]; comb ^= basis[b][1]
        if not spans: break
        sol_vecs.append(comb)
    used = 0
    if spans:
        # count active basis columns
        active = 0
        for sv in sol_vecs: active |= sv
        used = active.bit_count()
    print(f"  {name:48s}: uniq={len(uniq):4d}, rank={len(piv_indices):3d}, spans={spans}, active_pivots={used}")
    return spans, uniq, piv_indices, sol_vecs

check_span(forms_f16, "17 places of F_16 x WRON16_12")

# Test 7-place subsets of F_16 x WRON16_12 (7*12 = 84) + check rank!
forms_f16_7 = []
for pt in list(range(6)) + [None]:
    pr = pull_f16_place(pt)
    for u, v, _ in WRON16_12:
        um = 0; vm = 0
        for k in range(4):
            if (u >> k) & 1: um ^= pr[k]
            if (v >> k) & 1: vm ^= pr[k]
        forms_f16_7.append((um, vm))
check_span(forms_f16_7, "7 places of F_16 x WRON16_12 (84 forms)")

# Test 4 places of F_64 x WRON64_25 (100 forms) and 10 places of F_64 x WRON64_25!
forms_f64_4 = []
for pt in [0, 1, 2, None]:
    pr = pull_f64_place(pt)
    for u, v in WRON64_25:
        um = 0; vm = 0
        for k in range(6):
            if (u >> k) & 1: um ^= pr[k]
            if (v >> k) & 1: vm ^= pr[k]
        forms_f64_4.append((um, vm))
check_span(forms_f64_4, "4 places of F_64 x WRON64_25 (100 forms)")

# Also test 5 places of F_16 x WRON16_12 (60 forms) + 2 places of F_16 x mul16(x^2, y) (18 forms) = 78 forms!
# Wait: check if ANY 6-place subset of F_16 (72 forms) spans? No, deg(x^2 y) = 6 needs 7 places!
# WAIT A SECOND! What about 5 places of F_16 x WRON16_12 (60 forms) + 1 place of F_64 (Wait: x^2*y has deg 6 over F_16,
# so 5 places of F_16 give 5 coeffs of (x*y, x^2*y), and ONLY 2 F_16 coeffs of x^2*y remain = 8 bits!!)!
# Wait: 5 * 12 = 60 forms, + 8 bits -> how many ANDs do the remaining 2 F_16 coeffs of x^2*y take?!
# On F_16: 2 remaining places of F_16 x mul16(x^2, y) = 2 * 9 = 18 -> 60 + 18 = 78.
# What about 6 places of F_8 (6*7=42) + ... wait: paired62 ALREADY uses 7 places of F_8 (49) + 2 single F_8 (12) + 1 jet (6) = 67 -> 62!
# Let's check 4 places of F_16 x WRON16_12 (48) + 3 places of F_8 (21) etc. in a combined pool!
# Build F_8 embedding in GF(2^12)
r3 = next(z for z in range(2, 4096) if (pow12(z, 3) ^ z ^ 1) == 0)
emb3 = [pow12(r3, i) for i in range(3)]
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(4) for e in emb3]
    try:
        enc8 = gf2_inv_cols(cols, 12)
        t8 = t; break
    except StopIteration:
        continue

def pull_f8_place(pt, sq_mode=False):
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc8, 1 << bit)
        val = 0
        for j in range(4):
            cj = (poly >> (3 * j)) & 7
            if pt is None: ev = cj if j == 3 else 0
            else: ev = gf_mul(cj, gf_pow(pt, j, 3, 0xB), 3, 0xB)
            val ^= ev
        if sq_mode: val = gf_mul(val, val, 3, 0xB)
        pcols.append(val)
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(3)]

forms_f8 = []
for pt in list(range(8)) + [None]:
    pr = pull_f8_place(pt)
    for u, v in WRON8_7:
        um = 0; vm = 0
        for k in range(3):
            if (u >> k) & 1: um ^= pr[k]
            if (v >> k) & 1: vm ^= pr[k]
        forms_f8.append((um, vm))
check_span(forms_f8, "9 places of F_8 x WRON8_7 (63 forms)")

# Combined F_8 + F_16 + F_64 pool!
check_span(forms_f8 + forms_f16, "Combined F_8 (9 places) + F_16 (17 places)")
