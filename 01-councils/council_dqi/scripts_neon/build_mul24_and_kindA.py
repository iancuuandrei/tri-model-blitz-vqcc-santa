import random

# Build exact kind=='A' (24x24 -> 48) tensor and test:
# 1) Standard #47 cost = 99 (mul24) + 84 (2 x mul12) = 183 T!
# 2) Build exact 183-term seed for C++20 flip-graph!
# 3) Check GF(8)[t]/(m_4(t)) and GF(16)[t]/(m_3(t)) overcomplete pools for kind=='A'!
# Recall kind=='A':
#   Input1 (24b): head = (x: 0..11, y: 12..23)  [where x = c0 + 2a*c1, y = sqrt(c1) so c1 = y^2!]
#   Input2 (24b): n = (u: 0..11, v: 12..23)
#   Output (48b):
#     Out0 (0..11)  = y * u
#     Out1 (12..23) = y * v
#     Out2 (24..35) = x * u ^ 2048 * (y^2 * v)      [lo of (x + y^2*theta)*(u + v*theta)]
#     Out3 (36..47) = x * v ^ y^2 * u ^ y^2 * v     [hi of (x + y^2*theta)*(u + v*theta)]

def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def sq12(a): return mul12(a, a)
def dot(a, b): return (a & b).bit_count() & 1
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(2048, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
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
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    inv_rows = [r >> n for r in rows]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]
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

# Build 99-term mul24 (11 places of GF(16) x 9)
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
emb4 = [0, 1, w4, w4 ^ 1]
dec4 = {emb4[x0] ^ mul16(emb4[x1], 2): (x0, x1) for x0 in range(4) for x1 in range(4)}
def pull4(m2, s):
    return sum((dot(m2, dec4[1<<b][0] if s==0 else (dec4[1<<b][1] if s==1 else dec4[1<<b][0]^dec4[1<<b][1])) << b) for b in range(4))
MUL16_9_UV = [(pull4(a, s), pull4(b, s)) for s in range(3) for a, b in [(1,1),(2,2),(3,3)]]

g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [0]*16
for p in range(16):
    for b in range(4):
        if (p >> b) & 1: phi16[p] ^= gp16[b]
t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
basis_cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
coord_of = inv_gf2_cols(basis_cols, 24)
def eval_p16(packed24, p):
    cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: return cs[5]
    v = 0
    for c in reversed(cs): v = mul16(v, p) ^ c
    return v
def pull24(m4, p): return sum((dot(m4, eval_p16(coord_of[i], p)) << i) for i in range(24))

uv99 = [(pull24(u, p), pull24(v, p)) for p in list(range(10)) + [16] for u, v in MUL16_9_UV]
rows99 = [sum((((u>>i)&1) & ((v>>j)&1)) << k for k, (u, v) in enumerate(uv99)) for i in range(24) for j in range(24)]
rhs99 = [kmul(1<<i, 1<<j) for i in range(24) for j in range(24)]
w99 = solve_gf2(rows99, rhs99, 99)
MUL24_99 = [(u, v, w) for (u, v), w in zip(uv99, w99)]
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in MUL24_99:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == kmul(1<<i, 1<<j)
print("[VERIFIED 576/576] MUL24_99!")
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\mul24_seed.txt", "w") as f:
    f.write("99\n")
    for u, v, w in MUL24_99: f.write(f"{u} {v} {w}\n")

# Load MUL12_42
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\mul12_seed.txt") as f:
    n12 = int(f.readline())
    MUL12_42 = [tuple(map(int, f.readline().split())) for _ in range(n12)]

# Build 183-term kindA_seed.txt:
# Input1 = (x: 0..11, y: 12..23), transform (x, y) -> (x, y^2) for MUL24_99!
def pull_xy2(m24):
    lo = m24 & 4095
    hi = m24 >> 12
    hi_sq = sum((dot(hi, sq12(1<<i)) << i) for i in range(12))
    return lo | (hi_sq << 12)

kindA = []
for u, v, w in MUL24_99:
    kindA.append((pull_xy2(u), v, w << 24))
for u, v, w in MUL12_42:
    kindA.append((u << 12, v, w))         # y * u -> Out0
    kindA.append((u << 12, v << 12, w << 12)) # y * v -> Out1
assert len(kindA) == 183

# Verify 576/576!
for i in range(24):
    x = (1<<i) if i < 12 else 0
    y = (1<<(i-12)) if i >= 12 else 0
    for j in range(24):
        u = (1<<j) if j < 12 else 0
        v = (1<<(j-12)) if j >= 12 else 0
        g = 0
        for U, V, W in kindA:
            if ((U>>i)&1) and ((V>>j)&1): g ^= W
        o0 = mul12(y, u)
        o1 = mul12(y, v)
        o23 = kmul(x | (sq12(y) << 12), u | (v << 12))
        assert g == (o0 | (o1 << 12) | (o23 << 24)), (i, j)
print("[VERIFIED 576/576] kindA_183 seed built!")
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\kindA183_seed.txt", "w") as f:
    f.write("183\n")
    for U, V, W in kindA: f.write(f"{U} {V} {W}\n")
