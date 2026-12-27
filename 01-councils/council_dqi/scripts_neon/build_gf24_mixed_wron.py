import random

# MIXED GF(8) + GF(64) + CHAR-2 HASSE-JET GF(2^24) WRONSKIAN (Z*n, Z^2*n)!!
# Uses:
#   - 9 rational GF(8) places x 7 (WRON8_7) = 63
#   - k degree-2 GF(64) places x R(gf64_wron_best) (25 or lower!)
#   - 9 char-2 GF(8) derivative jets Z(p)^2 * n'(p) x 6 (MUL8_6) = 54
#   + optional degree-2 GF(64) single places (Z^2*n) x 15 (MUL64_15)!
# Over GF(2^24) = GF(8)[t]/(m_8(t))!

def dot(a, b): return (a & b).bit_count() & 1
def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 0xB << (i - 3)
    return r
def mul64(a, b):
    r = 0
    for i in range(6):
        if (b >> i) & 1: r ^= a << i
    for i in range(10, 5, -1):
        if (r >> i) & 1: r ^= 0x43 << (i - 6)
    return r
def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(2048, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)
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

# Load best GF(64) Wronskian from gf64_wron_best.txt!
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf64_wron_best.txt") as f:
    n64 = int(f.readline())
    WRON64_UV = [tuple(map(int, f.readline().split()))[:2] for _ in range(n64)]
print(f"Loaded GF(64) Wronskian rank = {len(WRON64_UV)}")

WRON8_7_UV = [(1, 1), (2, 3), (3, 6), (4, 5), (5, 2), (6, 7), (7, 4)]
MUL8_6_UV = [(m, m) for m in (1, 2, 3, 4, 5, 6)]

# Embed GF(8) into GF(64) (0x43) and GF(2^24)
g8_64 = next(x for x in range(2, 64) if (mul64(mul64(x, x), x) ^ x ^ 1) == 0)
g8p = [1, g8_64, mul64(g8_64, g8_64)]
emb8_64 = [(g8p[0] if p&1 else 0)^(g8p[1] if p&2 else 0)^(g8p[2] if p&4 else 0) for p in range(8)]
for a in range(8):
    for b in range(8):
        assert mul64(emb8_64[a], emb8_64[b]) == emb8_64[mul8(a, b)]

# Find distinct conjugate-pair roots in GF(64) \ GF(8) (there are (64-8)/2 = 28 degree-2 places of GF(8)!)
deg2_pts = []
seen64 = set(emb8_64)
for x in range(1, 64):
    if x not in seen64:
        # Frobenius over GF(8) is x^8!
        x2 = mul64(x, x); x4 = mul64(x2, x2); x8 = mul64(x4, x4)
        assert x8 != x
        deg2_pts.append(x)
        seen64.add(x); seen64.add(x8)
print(f"Found {len(deg2_pts)} degree-2 places of GF(8) (GF(64) places)!")

# Embed GF(8) into GF(2^12) c GF(2^24):
g8_12 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), x) ^ x ^ 1) == 0)
g8p12 = [1, g8_12, mul12(g8_12, g8_12)]
phi8 = [(g8p12[0] if p&1 else 0)^(g8p12[1] if p&2 else 0)^(g8p12[2] if p&4 else 0) for p in range(8)]
for a in range(8):
    for b in range(8):
        assert mul12(phi8[a], phi8[b]) == phi8[mul8(a, b)]

# Find degree-8 generator t of GF(2^24) over GF(8)
for cand in range(0x1001, 0x2000):
    tp = [1]
    for _ in range(7): tp.append(kmul(tp[-1], cand))
    co = inv_gf2_cols([kmul(phi8[1<<i], tp[j]) for j in range(8) for i in range(3)], 24)
    if co is not None:
        t8 = cand; co24_8 = co; break
print(f"GF(2^24) = GF(8)[t]/(m_8(t)) gen={hex(t8)}")

def ev24_8(packed24, p, op=''):
    cs = [(packed24 >> (3*j)) & 7 for j in range(8)]
    if op == 'deriv': cs = [cs[j] if (j % 2 == 1) else 0 for j in range(1, 8)] + [0]
    if p == 8:
        v = cs[7] if op != 'deriv' else cs[6] # Wait: deriv of deg-7 has deg-6 (coeff c_7 t^6)!
    else:
        v = 0
        for c in reversed(cs): v = mul8(v, p) ^ c
    return mul8(v, v) if op == 'sq' else v

def pull24_8(m3, p, op=''):
    return sum((dot(m3, ev24_8(co24_8[i], p, op)) << i) for i in range(24))

def ev24_64(packed24, pt64, op=''):
    cs = [emb8_64[(packed24 >> (3*j)) & 7] for j in range(8)]
    v = 0
    for c in reversed(cs): v = mul64(v, pt64) ^ c
    return mul64(v, v) if op == 'sq' else v

def pull24_64(m6, pt64, op=''):
    return sum((dot(m6, ev24_64(co24_8[i], pt64, op)) << i) for i in range(24))

# Standard 15-term GF(64) mul via 5 places of GF(4)!
def mul4(a, b):
    r = 0
    for i in range(2):
        if (b >> i) & 1: r ^= a << i
    return r ^ 7 if r & 4 else r
w4_64 = next(x for x in range(2, 64) if (mul64(x, x) ^ x ^ 1) == 0)
emb4_64 = [0, 1, w4_64, w4_64 ^ 1]
for cand in range(2, 64):
    tp4 = [1, cand, mul64(cand, cand)]
    co64_4 = inv_gf2_cols([mul64(emb4_64[1<<i], tp4[j]) for j in range(3) for i in range(2)], 6)
    if co64_4 is not None: break
def ev64_4(p6, pt):
    cs = [(p6 >> (2*j)) & 3 for j in range(3)]
    if pt == 4: return cs[2]
    v = 0
    for c in reversed(cs): v = mul4(v, pt) ^ c
    return v
MUL64_15_UV = [(sum(dot(u, ev64_4(co64_4[i], pt))<<i for i in range(6)),
                sum(dot(v, ev64_4(co64_4[i], pt))<<i for i in range(6)))
               for pt in range(5) for u, v in [(1,1),(2,2),(3,3)]]

rhs24 = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]

def solve_w(uv, rhs):
    piv = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for k, (u, v) in enumerate(uv):
                if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
            rh = rhs[24*i + j]
            while rv:
                b = rv.bit_length() - 1
                if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
                else: piv[b] = (rv, rh); break
            else:
                if rh != 0: return None, None, None
    piv_cols = sorted(piv.keys())
    for b in piv_cols:
        rv, rh = piv[b]
        for b2 in piv_cols:
            if b2 < b and ((rv >> b2) & 1): rv ^= piv[b2][0]; rh ^= piv[b2][1]
        piv[b] = (rv, rh)
    w0 = [0]*len(uv)
    for b, (_, rh) in piv.items(): w0[b] = rh
    return len(piv), sum(bool(x) for x in w0), [(u, v, w) for (u, v), w in zip(uv, w0) if w]

# Config A: 9 rational GF(8) x 7 (63) + 3 GF(64) x n64 + 7 GF(8) char-2 jets x 6 (42)!
uv_A = [(pull24_8(u, p), pull24_8(v, p)) for p in range(9) for u, v in WRON8_7_UV] + \
       [(pull24_64(u, pt), pull24_64(v, pt)) for pt in deg2_pts[:3] for u, v in WRON64_UV] + \
       [(pull24_8(u, p, 'sq'), pull24_8(v, p, 'deriv')) for p in range(7) for u, v in MUL8_6_UV]
rkA, nnzA, tA = solve_w(uv_A, rhs24)
print(f"Config A (9x7 + 3x{n64} + 7x6 = {len(uv_A)}): rank={rkA}, nnz={nnzA}")

# Config B: 9 rational GF(8) x 7 (63) + 3 GF(64) x n64 + 3 single GF(64) x 15 (45) + 1 jet x 6 (6)!
uv_B = [(pull24_8(u, p), pull24_8(v, p)) for p in range(9) for u, v in WRON8_7_UV] + \
       [(pull24_64(u, pt), pull24_64(v, pt)) for pt in deg2_pts[:3] for u, v in WRON64_UV] + \
       [(pull24_64(u, pt, 'sq'), pull24_64(v, pt, '')) for pt in deg2_pts[3:6] for u, v in MUL64_15_UV] + \
       [(pull24_8(u, 0, 'sq'), pull24_8(v, 0, 'deriv')) for u, v in MUL8_6_UV]
rkB, nnzB, tB = solve_w(uv_B, rhs24)
print(f"Config B (9x7 + 3x{n64} + 3x15 + 1x6 = {len(uv_B)}): rank={rkB}, nnz={nnzB}")

# Config C: OVERCOMPLETE 9 rational GF(8) x 7 + 4 GF(64) x n64 + 9 GF(8) jets x 6!
uv_C = [(pull24_8(u, p), pull24_8(v, p)) for p in range(9) for u, v in WRON8_7_UV] + \
       [(pull24_64(u, pt), pull24_64(v, pt)) for pt in deg2_pts[:4] for u, v in WRON64_UV] + \
       [(pull24_8(u, p, 'sq'), pull24_8(v, p, 'deriv')) for p in range(9) for u, v in MUL8_6_UV]
rkC, nnzC, tC = solve_w(uv_C, rhs24)
print(f"Config C (9x7 + 4x{n64} + 9x6 = {len(uv_C)}): rank={rkC}, nnz={nnzC}")

# Config D: OVERCOMPLETE 9 rational GF(8) x 7 + 6 GF(64) x n64!
uv_D = [(pull24_8(u, p), pull24_8(v, p)) for p in range(9) for u, v in WRON8_7_UV] + \
       [(pull24_64(u, pt), pull24_64(v, pt)) for pt in deg2_pts[:6] for u, v in WRON64_UV]
rkD, nnzD, tD = solve_w(uv_D, rhs24)
print(f"Config D (9x7 + 6x{n64} = {len(uv_D)}): rank={rkD}, nnz={nnzD}")

# Config E: OVERCOMPLETE 9 rational GF(8) x 7 + 7 GF(64) x n64 + 0 jets!
uv_E = [(pull24_8(u, p), pull24_8(v, p)) for p in range(9) for u, v in WRON8_7_UV] + \
       [(pull24_64(u, pt), pull24_64(v, pt)) for pt in deg2_pts[:7] for u, v in WRON64_UV]
rkE, nnzE, tE = solve_w(uv_E, rhs24)
print(f"Config E (9x7 + 7x{n64} = {len(uv_E)}): rank={rkE}, nnz={nnzE}")

# Collect best and run 30 random shuffles on best overcomplete pool!
best_t = None; best_n = 999
for nm, rk, nnz, tt in [('A',rkA,nnzA,tA),('B',rkB,nnzB,tB),('C',rkC,nnzC,tC),('D',rkD,nnzD,tD),('E',rkE,nnzE,tE)]:
    if nnz is not None and nnz < best_n: best_n, best_t = nnz, tt

# Also test random shuffles of Config A + C (with jets!)
if rkC is not None:
    rng = random.Random(2026)
    for tr in range(25):
        u2 = list(uv_C)
        # Put 9x7 first, then shuffle rest!
        head = u2[:63]; tail = u2[63:]; rng.shuffle(tail)
        _, nnz2, tt2 = solve_w(head + tail, rhs24)
        if nnz2 is not None and nnz2 < best_n:
            best_n, best_t = nnz2, tt2
            print(f"  shuf C tr={tr}: [NEW BEST!] nnz={best_n}")

if best_t is not None:
    for i in range(24):
        for j in range(24):
            g = 0
            for u, v, w in best_t:
                if ((u>>i)&1) and ((v>>j)&1): g ^= w
            assert g == rhs24[24*i + j]
    print(f"\n>>> [VERIFIED 576/576!!] MIXED GF(8)+GF(64)+JETS GF(2^24) WRONSKIAN = {best_n} (vs #47's 186!!)")
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf24_mixed_best.txt", "w") as f:
        f.write(f"{best_n}\n")
        for u, v, w in best_t: f.write(f"{u} {v} {w}\n")
