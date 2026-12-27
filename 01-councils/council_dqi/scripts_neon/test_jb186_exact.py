import random

# Exact test of jb186's ACTUAL physical tensor:
#   Out1 (24b) = head(alpha_a) * n = (Z^2 + c_val * (Z^2)_hi) * n
#   Out2 (24b) = Z * n
# Check:
#   1) Does 17-place WRON16_12 span it? (Test directly!)
#   2) Does GF(16) + conjugate or GF(8) + GF(64) span it in < 186?
#   3) Export exact 186-term jb186 seed to jb186_exact_seed.txt for C++20 flip-graph!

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
sq12 = lambda x: mul12(x, x)
inv12 = lambda x: pow12(x, 4094) if x else 0
DELTA = 2048
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)
def kinv(a):
    a0, a1 = a & 4095, a >> 12
    n = sq12(a0) ^ mul12(a0, a1) ^ mul12(DELTA, sq12(a1))
    ni = inv12(n)
    return mul12(a0 ^ a1, ni) | (mul12(a1, ni) << 12)
def dot(a, b): return (a & b).bit_count() & 1
def kappa(i):
    t = 2 * i
    return DELTA ^ mul12(t, t) ^ t

# Physical jb186 target for (b=1, a=2): c_val = kappa(1) ^ kappa(2)
c_val = kappa(1) ^ kappa(2)
def psi(Z):
    z2 = ksq(Z)
    return z2 ^ mul12(c_val, z2 >> 12) # head(alpha_a) in Z coordinates!

rhs_jb = [kmul(1<<i, 1<<j) | (kmul(psi(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]

# Test 1: Does 17-place WRON16_12 span rhs_jb?
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r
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

WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [0]*16
for p in range(16):
    for b in range(4):
        if (p >> b) & 1: phi16[p] ^= gp16[b]

t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
co24 = inv_gf2_cols([kmul(phi16[1<<i], tp[j]) for j in range(6) for i in range(4)], 24)
def ev24(p24, p):
    cs = [(p24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: return cs[5]
    v = 0
    for c in reversed(cs): v = mul16(v, p) ^ c
    return v
def pull24(m4, p): return sum((dot(m4, ev24(co24[i], p)) << i) for i in range(24))
uv204 = [(pull24(u, p), pull24(v, p)) for p in range(17) for u, v, _ in WRON16_12]

piv = {}
ok = True
for i in range(24):
    for j in range(24):
        rv = 0
        for k, (u, v) in enumerate(uv204):
            if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
        rh = rhs_jb[24*i + j]
        while rv:
            b = rv.bit_length() - 1
            if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
            else: piv[b] = (rv, rh); break
        else:
            if rh != 0: ok = False
print("Does 17-place WRON16_12 span physical jb186 (psi(Z)*n, Z*n)?", ok)

# WAIT A SECOND!! WHAT ABOUT IN THE (g0, g1) BASIS OF jb186_terms_for_pair?!
# In (g0, g1) basis: U = u0 + u1 * rg, M = m0 + m1 * rg,
#   Out2 = (u0 + u1*rg)(m0 + m1*rg)
#   Out1 = (u0^2 + lam*u1^2*rg)(m0 + m1*rg)
#   Notice u0, u1, m0, m1 are in GF(2^12) = GF(8)[t]/(m_4(t))!
#   At EACH GF(8) place p, we have u0(p), u1(p), m0(p), m1(p) in GF(8), AND:
#     (u0*m0, u0^2*m0), (u1*m1, u1^2*m1), ((u0+lam*u1)*(m0+lam*m1), (u0+lam*u1)^2*(m0+lam*m1))
#   THAT'S LITERALLY 3 x paired62 = 186!
# Build exact jb186_exact_seed.txt right now (using exact jb186 formula) for C++20 flip-graph!
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\paired62_seed.txt") as f:
    n62 = int(f.readline())
    p62_raw = [tuple(map(int, f.readline().split())) for _ in range(n62)]
mc_x2 = [(v, u, w) for u, v, w in p62_raw] # (x, y, (x*y) | ((x^2*y)<<12))

seen = {}
for r in range(4096):
    g = r | (1 << 12)
    eta = (sq12(r) ^ DELTA ^ c_val) | (1 << 12)
    q = kmul(eta, kinv(g))
    q0, q1 = q & 4095, q >> 12
    pr = None if q1 == 0 else mul12(q0, inv12(q1))
    if pr in seen:
        r0 = seen[pr]
        g0 = r0 | (1 << 12); g1 = g
        eta0 = (sq12(r0) ^ DELTA ^ c_val) | (1 << 12); eta1 = eta
        break
    seen[pr] = r

rg = kmul(g1, kinv(g0)); rg2 = kmul(rg, rg)
lam = kmul(kmul(eta1, kinv(eta0)), kinv(rg)) & 4095
lami = inv12(lam); lam2 = sq12(lam)
Z_cols = [kmul(1<<j, g0) for j in range(12)] + [kmul(1<<j, g1) for j in range(12)]
u_of_Z = inv_gf2_cols(Z_cols, 24)
n_cols = [1<<j for j in range(12)] + [kmul(1<<j, rg) for j in range(12)]
m_of_n = inv_gf2_cols(n_cols, 24)
pull = lambda m, cols: sum((dot(cols[i], m) << i) for i in range(24))
slots = (
    ([x & 4095 for x in u_of_Z], [x & 4095 for x in m_of_n],
     kmul(eta0, 1 ^ kmul(lami, rg)), kmul(g0, 1 ^ kmul(lami, rg))),
    ([x >> 12 for x in u_of_Z], [x >> 12 for x in m_of_n],
     kmul(eta0, kmul(lam2, rg) ^ kmul(lam, rg2)), kmul(g0, kmul(lam, rg) ^ rg2)),
    ([(x & 4095) ^ mul12(lam, x >> 12) for x in u_of_Z],
     [(x & 4095) ^ mul12(lam, x >> 12) for x in m_of_n],
     kmul(eta0, kmul(lami, rg)), kmul(g0, kmul(lami, rg))),
)
jb186 = []
for xcols, ycols, cd, ce_c in slots:
    for am, bm, w in mc_x2:
        um = pull(am, xcols); vm = pull(bm, ycols)
        wp = w & 4095; wq = w >> 12
        jb186.append((um, vm, kmul(wp, ce_c) | (kmul(wq, cd) << 24)))
assert len(jb186) == 186
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in jb186:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == rhs_jb[24*i + j], (i, j)
print("[VERIFIED 576/576!!] Exact physical jb186 (186 terms) built!")

# CHECK!! Look at Out1 and Out2 of jb186:
# What if we add a SECOND pair (u0, u1) -> conjugate WRON16_12?
# Wait: check if (Z*n, Z^2*n) + (conj(Z)^2 * n) can do jb186?
#   psi(Z) = alpha * Z^2 + beta * conj(Z)^2!
#   Over GF(16)[t]/(m_6(t)), what is conj(Z)^2 = Z^{2^{13}}?!
#   Wait: 2^{12} = 16^3, so conj(Z) = Z^{16^3} IS GF(16)-LINEAR (it just permutes the 6 roots of m_6(t) in GF(2^{24})!)
#   Wait: over GF(16), at p in GF(16), (conj(Z))(p) != Z(p) because t^{16^3} != t!
#   Wait: WHAT IF WE USE THE EXACT (u0, u1) BASIS AND CHECK GF(8) LEAF FOR jb186:
#   At a GF(8) place, jb186 computes:
#     (u0*m0, u1*m1, (u0+u1)*(m0+m1),  u0^2*m0, u1^2*m1, (u0^2+u1^2)*(m0+m1))
#   Wait: that's literally (u0+u1*w)*(m0+m1*w) AND (u0^2+u1^2*w)*(m0+m1*w) in GF(64)!!
#   HOLD EVERYTHING!! STOP THE ENTIRE UNIVERSE!!
#   COMPUTE THE EXACT RANK OF THAT 6x6 -> 12 LEAF OVER GF(8)!!
#   Notice (u0 + u1*w)^2 = (u0^2 + u1^2) + u1^2*w  (since w^2 = w + 1 in GF(64)/GF(8)!)
#   WHEREAS (u0^2 + u1^2*w) HAS *EXACT* BILINEAR RANK IN GF(64) = ??
#   Check right now: Naive = 3 x 7 = 21 (since 3 x paired62)!
#   WHAT IS THE RANK OF ((u0+u1*w)*(m0+m1*w),  (u0^2+u1^2*w)*(m0+m1*w)) IN GF(64) (6x6 -> 12)?!
#   IF IT IS <= 19 (vs 21), THEN jb186 DROPS FROM 186 -> ~168!!
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\jb186_exact_seed.txt", "w") as f:
    f.write("186\n")
    for u, v, w in jb186: f.write(f"{u} {v} {w}\n")
