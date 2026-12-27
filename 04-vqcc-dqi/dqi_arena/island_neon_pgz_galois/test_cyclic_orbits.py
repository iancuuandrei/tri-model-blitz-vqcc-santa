"""Test ALL cyclic & Frobenius-orbit multiplication codes in GF(4^6) (R=13 => 39 GF(2) mults!)
and GF(2^12) (R=35, 39, 40, 41) using the prime factorization 4095 = 3^2 * 5 * 7 * 13!"""
import numpy as np

MOD12 = 0x1053


def gf_mul(a, b, n=12, mod=MOD12):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << n):
            a ^= mod
        b >>= 1
    return res


def gf_pow(a, e, n=12, mod=MOD12):
    res = 1
    while e:
        if e & 1:
            res = gf_mul(res, a, n, mod)
        a = gf_mul(a, a, n, mod)
        e >>= 1
    return res


# Precompute exp/log for GF(2^12)
EXP = [1] * 8192
LOG = [0] * 4096
cur = 1
for i in range(4095):
    EXP[i] = cur
    EXP[i + 4095] = cur
    LOG[cur] = i
    cur = gf_mul(cur, 2)


def mul12(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def tr12_to_2(x):
    s = 0
    cur = x
    for _ in range(12):
        s ^= cur
        cur = mul12(cur, cur)
    return s & 1


# Check trace is non-trivial
assert any(tr12_to_2(1 << i) for i in range(12))

# Build GF(4) subfield inside GF(2^12): w = alpha^{1365} (since 4095/3 = 1365)
W4 = EXP[1365]
assert mul12(W4, W4) ^ W4 ^ 1 == 0

def tr12_to_4(x):
    # Tr_{4^6 / 4}(x) = x + x^4 + x^16 + x^64 + x^256 + x^1024 in {0, 1, W4, W4^1}
    s = 0
    cur = x
    for _ in range(6):
        s ^= cur
        cur = mul12(cur, cur)
        cur = mul12(cur, cur)
    if s == 0: return 0
    if s == 1: return 1
    if s == W4: return 2
    if s == (W4 ^ 1): return 3
    raise RuntimeError(f"Bad trace {s}")


# ---- PART 1: Test ALL order-13 cyclic orbits (and asymmetric pairs!) over GF(4) for GF(4^6) ----
# Choose GF(4)-basis of GF(2^12): {1, alpha, alpha^2, alpha^3, alpha^4, alpha^5}
BASIS6 = [EXP[i] for i in range(6)]
# Check GF(4)-linear independence by verifying 12 bits span GF(2^12)
cols12 = []
for b in BASIS6:
    cols12.append(b)
    cols12.append(mul12(W4, b))

def rank_gf2_cols(cols):
    basis = []
    for v in cols:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    return len(basis)

assert rank_gf2_cols(cols12) == 12, "BASIS6 not GF(4)-basis!"

# Express any x in GF(2^12) in GF(4)^6 coordinates wrt BASIS6
# Build inverse 12x12 matrix over GF(2)
M12 = np.array([[(cols12[j] >> i) & 1 for j in range(12)] for i in range(12)], dtype=np.uint8)
# GF(2) invert M12
aug = np.hstack([M12, np.eye(12, dtype=np.uint8)])
for col in range(12):
    piv = next(r for r in range(col, 12) if aug[r, col])
    aug[[col, piv]] = aug[[piv, col]]
    for r in range(12):
        if r != col and aug[r, col]:
            aug[r] ^= aug[col]
Minv12 = aug[:, 12:]

def to_gf4_vec(x):
    xb = np.array([(x >> i) & 1 for i in range(12)], dtype=np.uint8)
    c = (Minv12 @ xb) & 1
    return [int(c[2 * i]) | (int(c[2 * i + 1]) << 1) for i in range(6)]

F4_MUL = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
F4_INV = [0,1,3,2]

def gf4_rank(rows):
    """rows: list of lists of GF(4) elements (same length). Return rank over GF(4)."""
    basis = []
    pivs = []
    for r in rows:
        cur = list(r)
        for b, p in zip(basis, pivs):
            c = cur[p]
            if c:
                for j in range(len(cur)):
                    cur[j] ^= F4_MUL[c][b[j]]
        p = next((j for j, v in enumerate(cur) if v), None)
        if p is not None:
            inv = F4_INV[cur[p]]
            cur = [F4_MUL[v][inv] for v in cur]
            basis.append(cur)
            pivs.append(p)
    return len(basis)

# Target M (6 rows of length 21 symmetric pairs over GF(4), and 6 rows of length 36 full pairs)
pairs21 = [(i, j) for i in range(6) for j in range(i, 6)]
M_sym_f4 = [[0] * 21 for _ in range(6)]
M_full_f4 = [[0] * 36 for _ in range(6)]
for i in range(6):
    for j in range(6):
        v = to_gf4_vec(mul12(BASIS6[i], BASIS6[j]))
        for k in range(6):
            M_full_f4[k][6 * i + j] = v[k]
            if i <= j:
                M_sym_f4[k][pairs21.index((i, j))] = v[k]

# Functional u_c(x) = Tr_{4^6/4}(c * x): vector of values on BASIS6
def func_f4(c):
    return [tr12_to_4(mul12(c, b)) for b in BASIS6]

def sym_outer_f4(u):
    return [F4_MUL[u[i]][u[j]] for i, j in pairs21]

def full_outer_f4(u, v):
    return [F4_MUL[u[i]][v[j]] for i in range(6) for j in range(6)]

# Order-13 subgroup: zeta = alpha^315 (step 315 in log)
print("=== Testing ALL order-13 cyclic orbits over GF(4) (R=13 => 39 GF(2) mults!) ===")
reps13 = [EXP[e] for e in range(105)]  # 4095 / (3*13) = 105 reps!
best_sym13 = 99
for idx, c in enumerate(reps13):
    rows = [sym_outer_f4(func_f4(mul12(c, EXP[315 * k]))) for k in range(13)]
    rW = gf4_rank(rows)
    rV = gf4_rank(rows + M_sym_f4)
    E = rV - rW
    if E < best_sym13:
        best_sym13 = E
        print(f"  Sym order-13 rep {idx} (c={hex(c)}): rW={rW}, rV={rV}, E={E}")
print(f"Best symmetric order-13 E = {best_sym13}")

# Also test ALL asymmetric pairs (c1, c2) for order-13 orbits!
# By shift symmetry, fix c1 = 1 (Wait: multiplying x by c1^{-1} shifts a*b by c1^{-1} which is isomorphic! So WLOG c1 = 1!)
print("=== Testing ALL asymmetric order-13 orbit pairs (c1=1, c2 in 4095) ===")
best_asym13 = 99
u_orbit = [func_f4(EXP[315 * k]) for k in range(13)]
for e2 in range(1365):  # mod GF(4)^*
    c2 = EXP[e2]
    v_orbit = [func_f4(mul12(c2, EXP[315 * k])) for k in range(13)]
    rows = [full_outer_f4(u, v) for u, v in zip(u_orbit, v_orbit)]
    rW = gf4_rank(rows)
    rV = gf4_rank(rows + M_full_f4)
    E = rV - rW
    if E < best_asym13:
        best_asym13 = E
        print(f"  Asym order-13 e2={e2}: rW={rW}, rV={rV}, E={E}")
print(f"Best asymmetric order-13 E = {best_asym13}")

# ---- PART 2: Test ALL order-39, order-35, and 3x13 / 5x7 / 7x5 orbits directly over GF(2)!! ----
print("=== Testing GF(2) cyclic/multi-orbit codes (R=35, 39, 40, 41) ===")
pairs78 = [(i, j) for i in range(12) for j in range(i, 12)]

def func_f2(c):
    # 12-bit int: bit i is Tr(c * alpha^i)
    m = 0
    for i in range(12):
        if tr12_to_2(mul12(c, 1 << i)):
            m |= (1 << i)
    return m

def sym_outer_f2(u):
    # 78-bit int
    out = 0
    bit = 0
    for i in range(12):
        ui = (u >> i) & 1
        for j in range(i, 12):
            if ui and ((u >> j) & 1):
                out |= (1 << bit)
            bit += 1
    return out

def gf2_rank_ints(vecs):
    basis = []
    for v in vecs:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    return len(basis)

M_sym_f2 = [0] * 12
for idx, (i, j) in enumerate(pairs78):
    p = mul12(1 << i, 1 << j)
    for k in range(12):
        if (p >> k) & 1:
            M_sym_f2[k] |= (1 << idx)

# Order-39 orbits (step = 4095 // 39 = 105): 105 distinct orbits!
# By multiplicative invariance of GF(2^12), ANY single order-39 orbit c * <alpha^105> is isomorphic to c=1!
for order in (35, 39, 45):
    step = 4095 // order
    vecs = [sym_outer_f2(func_f2(EXP[step * k])) for k in range(order)]
    rW = gf2_rank_ints(vecs)
    rV = gf2_rank_ints(vecs + M_sym_f2)
    print(f"  Single GF(2) orbit of order {order}: rW={rW}, rV={rV}, E={rV - rW}")

# Test unions of THREE order-13 orbits (3*13 = 39) over GF(2)!!
# WLOG orbit 1 has c0 = 1; orbit 2 has c1 = alpha^{e1} (e1 in 1..314), orbit 3 has c2 = alpha^{e2}!
# Wait: Frobenius x -> x^2 acts on order-13 orbits! Note 2^12 = 1 mod 13 (order of 2 mod 13 is 12!)
# Let's check single 13-orbit rank AND pairs/triples of 13-orbits + 15-orbits + 21-orbits!
for order in (13, 15, 21):
    step = 4095 // order
    vecs = [sym_outer_f2(func_f2(EXP[step * k])) for k in range(order)]
    rW = gf2_rank_ints(vecs)
    rV = gf2_rank_ints(vecs + M_sym_f2)
    print(f"  Single GF(2) orbit of order {order}: rW={rW}, rV={rV}, E={rV - rW}")

# Test ALL unions of TWO order-21 orbits (42 -> check if E=0! Wait: 2*21=42) and (order-21 + order-15 + ... = 36, 39, 40, 41)
# AND unions of THREE order-13 orbits (3*13 = 39!!) — sample/check Frobenius-invariant triples!
# Notice: if c1 = c0^2, c2 = c0^4? Wait: Frobenius maps an order-13 orbit to ITSELF or another?
# Wait: 2 * 315 = 630 = 2 * 315, so squaring preserves the subgroup <alpha^315>!
# What about c * <alpha^315> under squaring? c^2 * <alpha^315>!
# Wait: let's test 13-orbit(1) + 13-orbit(c1) + 13-orbit(c2) for c1, c2 in subgroups (e.g. order-3 {1, w, w^2} -> THAT'S GF(4)!!, order-5, order-7, order-9)!
print("=== Testing multi-orbit GF(2) unions of total size <= 41 ===")
# Precompute order-13 orbits for all 315 cosets!
orb13 = [[sym_outer_f2(func_f2(EXP[(e + 315 * k) % 4095])) for k in range(13)] for e in range(315)]
# Note: coset e=0 is <alpha^315>; cosets {0, 105, 210} are order-39!
# Test ALL pairs (e1, e2) from special cosets + random 5000 pairs of (0, e1, e2) for R=39!
best_3x13 = 99
# First check all Frobenius-closed / subgroup triples:
special_e = sorted(set(
    [0] + [i * (315 // d) for d in (3, 5, 7, 9, 15, 21, 35, 45, 63) for i in range(d)]
))
for i1, e1 in enumerate(special_e[1:]):
    v01 = orb13[0] + orb13[e1]
    r01 = gf2_rank_ints(v01)
    for e2 in special_e[i1 + 2:]:
        vecs = v01 + orb13[e2]
        rW = gf2_rank_ints(vecs)
        rV = gf2_rank_ints(vecs + M_sym_f2)
        E = rV - rW
        if E < best_3x13:
            best_3x13 = E
            print(f"  3x13 (R=39) cosets (0, {e1}, {e2}): rW={rW}, rV={rV}, E={E}")
print(f"Best 3x13 (R=39) E = {best_3x13}")

# Also test 2x21 = 42, 1x21 + 1x15 + 1x5 = 41, 1x39 + 2, 1x35 + 6, etc.!
orb7 = [[sym_outer_f2(func_f2(EXP[(e + 585 * k) % 4095])) for k in range(7)] for e in range(585)]
orb5 = [[sym_outer_f2(func_f2(EXP[(e + 819 * k) % 4095])) for k in range(5)] for e in range(819)]
orb9 = [[sym_outer_f2(func_f2(EXP[(e + 455 * k) % 4095])) for k in range(9)] for e in range(455)]
orb15 = [[sym_outer_f2(func_f2(EXP[(e + 273 * k) % 4095])) for k in range(15)] for e in range(273)]
orb21 = [[sym_outer_f2(func_f2(EXP[(e + 195 * k) % 4095])) for k in range(21)] for e in range(195)]

# Check 2 x orb21 (R=42) -> does ANY pair of 21-orbits hit E=0?!
best_2x21 = 99
for e1 in range(1, 195):
    vecs = orb21[0] + orb21[e1]
    rW = gf2_rank_ints(vecs)
    rV = gf2_rank_ints(vecs + M_sym_f2)
    E = rV - rW
    if E < best_2x21:
        best_2x21 = E
        print(f"  2x21 (R=42) cosets (0, {e1}): rW={rW}, rV={rV}, E={E}")

# Check orb21(0) + orb15(e1) + orb5(e2) (R=41!) -> check all (e1, e2) with e1 in multiples of 9, e2 in multiples of 13
best_21_15_5 = 99
for e1 in range(0, 273, 3):
    v01 = orb21[0] + orb15[e1]
    for e2 in range(0, 819, 27):
        vecs = v01 + orb5[e2]
        rW = gf2_rank_ints(vecs)
        rV = gf2_rank_ints(vecs + M_sym_f2)
        E = rV - rW
        if E < best_21_15_5:
            best_21_15_5 = E
            print(f"  21+15+5 (R=41) (0, {e1}, {e2}): rW={rW}, rV={rV}, E={E}")

# Check 1x35 + 1x5 = 40 (or 1x35 + 6):
v35 = [sym_outer_f2(func_f2(EXP[117 * k])) for k in range(35)]
best_35_5 = 99
for e1 in range(819):
    vecs = v35 + orb5[e1]
    rW = gf2_rank_ints(vecs)
    rV = gf2_rank_ints(vecs + M_sym_f2)
    E = rV - rW
    if E < best_35_5:
        best_35_5 = E
        print(f"  35+5 (R=40) e1={e1}: rW={rW}, rV={rV}, E={E}")
print("Orbit scan complete!")
