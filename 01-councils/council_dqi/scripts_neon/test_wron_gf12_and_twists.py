import random

# Test 1: 17-place WRON16_12 on GF(2^12) = GF(16)[t]/(m_3(t)) for paired62 (vs 62!)
# Test 2: 17-place WRON16_12 with per-place GF(16) twists + derivative jets on GF(2^24) Wronskian (vs 172!)
# Test 3: Also test 17-place WRON16_12 on GF(2^24) aligned166 / kindA183!

def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def sq12(a): return mul12(a, a)
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(2048, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)
def dot(a, b): return (a & b).bit_count() & 1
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

# TEST 1: GF(2^12) = GF(16)[t]/(m_3(t)) with 17 places x WRON16_12!
for cand in range(2, 4096):
    tp = [1, cand, mul12(cand, cand)]
    co = inv_gf2_cols([mul12(phi16[1<<i], tp[j]) for j in range(3) for i in range(4)], 12)
    if co is not None:
        t3 = cand; co12 = co; break
print(f"GF(2^12) = GF(16)[t]/(m_3(t)) gen={t3}")

def ev12_16(packed12, p):
    cs = [(packed12 >> (4*j)) & 15 for j in range(3)]
    if p == 16: return cs[2]
    v = 0
    for c in reversed(cs): v = mul16(v, p) ^ c
    return v
def pull12_16(m4, p): return sum((dot(m4, ev12_16(co12[i], p)) << i) for i in range(12))

uv12 = [(pull12_16(u, p), pull12_16(v, p)) for p in range(17) for u, v, _ in WRON16_12]
rhs12 = [mul12(1<<i, 1<<j) | (mul12(sq12(1<<i), 1<<j) << 12) for i in range(12) for j in range(12)]
piv = {}
for i in range(12):
    for j in range(12):
        rv = 0
        for k, (u, v) in enumerate(uv12):
            if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
        rh = rhs12[12*i + j]
        while rv:
            b = rv.bit_length() - 1
            if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
            else: piv[b] = (rv, rh); break
        else: assert rh == 0
piv_cols = sorted(piv.keys())
for b in piv_cols:
    rv, rh = piv[b]
    for b2 in piv_cols:
        if b2 < b and ((rv >> b2) & 1): rv ^= piv[b2][0]; rh ^= piv[b2][1]
    piv[b] = (rv, rh)
nnz12 = sum(1 for _, (_, rh) in piv.items() if rh)
print(f"TEST 1 (GF(2^12) paired62 via 17xWRON16_12): M={len(uv12)}, rank={len(piv)}, nnz={nnz12} (vs 62!)")

# TEST 2: GF(2^24) Wronskian with PER-PLACE GF(16) SCALING TWISTS (a_p*x, b_p*y) on WRON16_12!
# Notice: if we twist WRON16_12 by (x -> a*x, y -> b*y), the forms change (u' = a^T u, v' = b^T v),
# which changes the rank of the 17-place union!!
t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
co24 = inv_gf2_cols([kmul(phi16[1<<i], tp[j]) for j in range(6) for i in range(4)], 24)
def ev24_16(packed24, p):
    cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: return cs[5]
    v = 0
    for c in reversed(cs): v = mul16(v, p) ^ c
    return v
def pull24(m4, p): return sum((dot(m4, ev24_16(co24[i], p)) << i) for i in range(24))
def twist4(m4, a):
    return sum((dot(m4, mul16(a, 1<<b)) << b) for b in range(4))

rhs24 = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]

# Also check: what is the rank of ALL 17 places x 16 full GF(16) bilinear forms? (upper bound on space dim!)
# Wait: for a given per-place twist (a_p, b_p), check rank & nnz!
rng = random.Random(2026)
best24 = 999
for tr in range(25):
    if tr == 0:
        tw = [(1, 1)] * 17
    elif tr < 15:
        # Try SAME twist (a, b) at all places, or power twist (p^k, 1)!
        a = 1 + (tr % 15); b = 1 + ((tr * 3) % 15)
        tw = [(a, b)] * 17
    else:
        tw = [(rng.randrange(1, 16), rng.randrange(1, 16)) for _ in range(17)]
    uv = [(pull24(twist4(u, tw[p][0]), p), pull24(twist4(v, tw[p][1]), p)) for p in range(17) for u, v, _ in WRON16_12]
    piv = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for k, (u, v) in enumerate(uv):
                if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
            rh = rhs24[24*i + j]
            while rv:
                b = rv.bit_length() - 1
                if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
                else: piv[b] = (rv, rh); break
            else: assert rh == 0
    piv_cols = sorted(piv.keys())
    for b in piv_cols:
        rv, rh = piv[b]
        for b2 in piv_cols:
            if b2 < b and ((rv >> b2) & 1): rv ^= piv[b2][0]; rh ^= piv[b2][1]
        piv[b] = (rv, rh)
    nnz = sum(1 for _, (_, rh) in piv.items() if rh)
    if nnz < best24 or tr in (0, 1, 15):
        print(f"  twist tr={tr:2d}: rank={len(piv)}, nnz={nnz}")
        if nnz < best24:
            best24 = nnz
            best_terms24 = [(uv[b][0], uv[b][1], rh) for b, (_, rh) in piv.items() if rh]

# Verify best_terms24 576/576!
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in best_terms24:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == rhs24[24*i + j]
print(f"TEST 2 BEST (VERIFIED 576/576): rank={best24}")
