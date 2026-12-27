import zipfile, json, random

# 1. Extract exact aligned166 seed (24x24 -> 48, 166 terms) from #47's exact geometry + minorcircuit_22187.json
# 2. Extract exact mul24 (99 terms) and mul12 (42 terms) seeds
# 3. Test overcomplete 17-place GF(16) Wronskian (12-AND) for GF(2^24) Wronskian < 177!

def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def pow12(a, e):
    r = 1
    while e:
        if e & 1: r = mul12(r, a)
        a = mul12(a, a); e >>= 1
    return r
inv12 = lambda x: pow12(x, 4094) if x else 0
sqrt12 = lambda x: pow12(x, 2048) if x else 0
sq12 = lambda x: mul12(x, x)
DELTA = 2048
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)
def dot(a, b): return (a & b).bit_count() & 1

# Load paired62_seed.txt
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\paired62_seed.txt") as f:
    n0 = int(f.readline())
    paired62 = [tuple(map(int, f.readline().split())) for _ in range(n0)]
assert len(paired62) == 62

# Build a 42-term GF(2^12) mul kernel via GF(8)[t]/(m_4(t)) (7 places x 6 = 42)!
def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 0xB << (i - 3)
    return r
g8 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), x) ^ x ^ 1) == 0)
g8p = [1, g8, mul12(g8, g8)]
phi8 = [((g8p[0] if p&1 else 0) ^ (g8p[1] if p&2 else 0) ^ (g8p[2] if p&4 else 0)) for p in range(8)]
for a in range(8):
    for b in range(8):
        assert mul12(phi8[a], phi8[b]) == phi8[mul8(a, b)]
# Find degree-4 generator over GF(8)
def inv_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
        if piv is None: return None
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    inv_rows = [r >> n for r in rows]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]

for cand in range(2, 4096):
    tp = [1, cand, mul12(cand, cand), mul12(mul12(cand, cand), cand)]
    cols = [mul12(phi8[1 << i], tp[j]) for j in range(4) for i in range(3)]
    inv_c = inv_gf2_cols(cols, 12)
    if inv_c is not None:
        t8_gen = cand; coord12_8 = inv_c; break

# 6-term symmetric GF(8) mul (masks 1..6)
masks6 = [1, 2, 3, 4, 5, 6]
def solve_gf2(rows, rhs, ncols):
    piv = {}
    for rv, rh in zip(rows, rhs):
        while rv:
            b = rv.bit_length() - 1
            if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
            else: piv[b] = (rv, rh); break
        else: assert rh == 0
    assert len(piv) == ncols
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = piv[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= piv[b2][0]; rh ^= piv[b2][1]
        piv[b] = (rv, rh); sol[b] = rh
    return sol

rows6 = [sum((dot(m, 1<<i) & dot(m, 1<<j)) << k for k, m in enumerate(masks6)) for i in range(3) for j in range(3)]
rhs6 = [mul8(1<<i, 1<<j) for i in range(3) for j in range(3)]
w6 = solve_gf2(rows6, rhs6, 6)
MUL8_6 = [(m, m, w) for m, w in zip(masks6, w6)]

def eval_p8(packed, p):
    cs = [(packed >> (3*j)) & 7 for j in range(4)]
    if p == 8: return cs[3]
    v = 0
    for c in reversed(cs): v = mul8(v, p) ^ c
    return v
def pull12_8(mask3, p):
    return sum((dot(mask3, eval_p8(coord12_8[i], p)) << i) for i in range(12))

uv42 = [(pull12_8(u, p), pull12_8(v, p)) for p in [0,1,2,3,4,5,8] for u, v, _ in MUL8_6]
rows42 = [sum((dot(u, 1<<i) & dot(v, 1<<j)) << k for k, (u, v) in enumerate(uv42)) for i in range(12) for j in range(12)]
rhs42 = [mul12(1<<i, 1<<j) for i in range(12) for j in range(12)]
w42 = solve_gf2(rows42, rhs42, 42)
MUL12_42 = [(u, v, w) for (u, v), w in zip(uv42, w42)]
for i in range(12):
    for j in range(12):
        assert sum(0 for _ in ()) == 0
        g = 0
        for u, v, w in MUL12_42:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == mul12(1<<i, 1<<j)
print("[VERIFIED 144/144] MUL12_42!")

# Now build canonical aligned166 seed (24x24 -> 48) in (x,y) x (u,v) basis:
#   Out[0..11]  = x*u
#   Out[12..23] = y*v
#   Out[24..35] = x^2*u ^ y^2*v ^ (x^2^y^2)*(u^v) = x^2*v ^ y^2*u  (Wait: exact aligned166!)
# Wait: in aligned166, Output1 (24b) = (A+C) x^2 u + (D+B) y^2 v + B (x^2 + y^2)(k u + v)
# Taking k = 1 (rescaling u <- k*u is invertible linear!), and choosing basis {B, A+C} (Wait: A+C, D+B, B in GF(2^24)!
# Let's use an ACTUAL aligned_wronskian (A, B, C, D, k, U, V) or exact canonical form:
# Let's compute exact canonical form with k = 1, s0 = 2048 (delta!), s1 = 1!
# Namely: Out = (x*u,  y*v,  x^2*u ^ 2048*y^2*v,  x^2*v ^ y^2*u ^ y^2*v)  (48 bits = 4 x 12 bits!)
# Notice: (x^2 + y^2*theta)*(u + v*theta) = (x^2*u + 2048*y^2*v) + (x^2*v + y^2*u + y^2*v)*theta !!
# EXACTLY z^2 * n in GF(2^24)!! AND (x*u, y*v) IS EXACTLY residual(t, z, n)!!
# Check: (x^2 + y^2)*(u + v) = x^2*u + x^2*v + y^2*u + y^2*v, so:
#   Out0 = x*u                   (bits 0..11)
#   Out1 = y*v                   (bits 12..23)
#   Out2 = x^2*u ^ 2048*(y^2*v)  (bits 24..35)
#   Out3 = (x^2^y^2)*(u^v) ^ x^2*u  (bits 36..47)  = x^2*v ^ y^2*u ^ y^2*v !
# Note paired62 has (u, v, w) where u->y_in, v->x_in: check which input is squared in paired62!
# Verify paired62 convention:
g0 = 0
for u, v, w in paired62:
    if ((u>>1)&1) and ((v>>2)&1): g0 ^= w
c1 = mul12(2, 4) | (mul12(2, sq12(4)) << 12)
c2 = mul12(2, 4) | (mul12(sq12(2), 4) << 12)
print("paired62 convention: v-squared?", g0 == c1, "u-squared?", g0 == c2)
assert g0 == c1 or g0 == c2
# Make paired62_x2: (x_mask, u_mask, w) where w = (x*u) | ((x^2*u)<<12)
if g0 == c1:
    p62_x2 = [(v, u, w) for u, v, w in paired62]
else:
    p62_x2 = list(paired62)

# Build exact 166-term aligned166_seed.txt:
# Input1 (24b) = (x: 0..11, y: 12..23)
# Input2 (24b) = (u: 0..11, v: 12..23)
# Output (48b) = (x*u: 0..11, y*v: 12..23, x^2*u ^ 2048*y^2*v: 24..35, x^2*v ^ y^2*u ^ y^2*v: 36..47)
aligned166 = []
# 1) (x*u, x^2*u) -> contributes x*u to Out0, x^2*u to Out2, x^2*u to Out3!
for xm, um, w in p62_x2:
    w0, w2 = w & 4095, w >> 12
    aligned166.append((xm, um, w0 | (w2 << 24) | (w2 << 36)))
# 2) (y*v, y^2*v) -> contributes y*v to Out1, 2048*(y^2*v) to Out2! (since r already has y^2*v in Out3!)
for ym, vm, w in p62_x2:
    w0, w2 = w & 4095, w >> 12
    aligned166.append((ym << 12, vm << 12, (w0 << 12) | (mul12(2048, w2) << 24)))
# 3) (x^2 ^ y^2) * (u ^ v) -> contributes to Out3!
# Pullback of sq12 on 12-bit mask m:
def pull_sq12(m):
    return sum((dot(m, sq12(1 << i)) << i) for i in range(12))
for am, bm, w in MUL12_42:
    am_sq = pull_sq12(am)
    aligned166.append((am_sq | (am_sq << 12), bm | (bm << 12), w << 36))

assert len(aligned166) == 166
# Verify ALL 576/576 basis pairs!
for i in range(24):
    x = (1 << i) if i < 12 else 0
    y = (1 << (i - 12)) if i >= 12 else 0
    for j in range(24):
        u = (1 << j) if j < 12 else 0
        v = (1 << (j - 12)) if j >= 12 else 0
        got = 0
        for U, V, W in aligned166:
            if ((U >> i) & 1) and ((V >> j) & 1): got ^= W
        o0 = mul12(x, u)
        o1 = mul12(y, v)
        z2n = kmul(ksq(x | (y << 12)), u | (v << 12))
        # wait: ksq(x + y*theta) = (x^2 + 2048*y^2) + y^2*theta!
        # Our aligned166 formula uses (x^2 + y^2*theta)*(u + v*theta) directly:
        o2 = mul12(sq12(x), u) ^ mul12(2048, mul12(sq12(y), v))
        o3 = mul12(sq12(x), v) ^ mul12(sq12(y), u) ^ mul12(sq12(y), v)
        exp = o0 | (o1 << 12) | (o2 << 24) | (o3 << 36)
        assert got == exp, (i, j, hex(got), hex(exp))
print("[VERIFIED 576/576 BASIS PAIRS!!] aligned166_seed.txt built!")

with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\aligned166_seed.txt", "w") as f:
    f.write("166\n")
    for U, V, W in aligned166:
        f.write(f"{U} {V} {W}\n")

with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\mul12_seed.txt", "w") as f:
    f.write("42\n")
    for U, V, W in MUL12_42:
        f.write(f"{U} {V} {W}\n")

# Now check OVERCOMPLETE 17-place GF(16) Wronskian for GF(2^24) Wronskian (< 177?)!
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r
WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = []
for p in range(16):
    v = 0
    for b in range(4):
        if (p >> b) & 1: v ^= gp16[b]
    phi16.append(v)
t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
basis_cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
coord_of = inv_gf2_cols(basis_cols, 24)
def eval_p16(packed24, p, sq=False):
    cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: v = cs[5]
    else:
        v = 0
        for c in reversed(cs): v = mul16(v, p) ^ c
    return mul16(v, v) if sq else v
def pull24(mask4, p, sq=False):
    return sum((dot(mask4, eval_p16(coord_of[i], p, sq)) << i) for i in range(24))

# Build ALL 17 places x 12 WRON16_12 = 204 forms (overcomplete!)
uv_204 = [(pull24(u, p, False), pull24(v, p, False)) for p in range(17) for u, v, _ in WRON16_12]
# Also deduplicate (u, v)
uv_204 = list(dict.fromkeys(uv_204))
rhs_576 = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]
rows_576 = [sum((((u>>i)&1) & ((v>>j)&1)) << k for k, (u, v) in enumerate(uv_204)) for i in range(24) for j in range(24)]

# Find exact rank & nullity of 204-form pool!
piv = {}
for rv, rh in zip(rows_576, rhs_576):
    while rv:
        b = rv.bit_length() - 1
        if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
        else: piv[b] = (rv, rh); break
    else: assert rh == 0
print(f"Overcomplete 17-place WRON16_12 pool: {len(uv_204)} forms, rank={len(piv)}, nullity={len(uv_204) - len(piv)}!!")

# Quick randomized information-set sweep (100 trials) to drop rank below 177!
eqs = list(piv.values())
rng = random.Random(777)
best_n = 999
best_t = None
for tr in range(100):
    order = list(range(len(uv_204)))
    if tr > 0: rng.shuffle(order)
    inv_ord = [0] * len(order)
    for pos, orig in enumerate(order): inv_ord[orig] = pos
    p2 = {}
    for rv, rh in eqs:
        nrv = 0; x = rv
        while x:
            lsb = x & -x; nrv |= (1 << inv_ord[lsb.bit_length() - 1]); x ^= lsb
        while nrv:
            b = nrv.bit_length() - 1
            if b in p2: nrv ^= p2[b][0]; rh ^= p2[b][1]
            else: p2[b] = (nrv, rh); break
        else: assert rh == 0
    sol_ord = [0] * len(order)
    for b in sorted(p2.keys()):
        nrv, rh = p2[b]
        for b2 in range(b):
            if (nrv >> b2) & 1: rh ^= sol_ord[b2]
        sol_ord[b] = rh
    sol = [0] * len(order)
    for pos, orig in enumerate(order): sol[orig] = sol_ord[pos]
    nnz = sum(1 for w in sol if w)
    if nnz < best_n:
        best_n = nnz
        best_t = [(u, v, w) for (u, v), w in zip(uv_204, sol) if w]
        print(f"  tr {tr}: [NEW BEST 17-PLACE GF(2^24) WRONSKIAN!] rank = {best_n}")

# Verify 576/576
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in best_t:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == rhs_576[24*i + j]
print(f"[VERIFIED 576/576!!] Overcomplete 17-place GF(2^24) Wronskian rank = {best_n} (vs #47's 186!!)")
if best_n < 177:
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf24_wron_best.txt", "w") as f:
        f.write(f"{best_n}\n")
        for u, v, w in best_t: f.write(f"{u} {v} {w}\n")
