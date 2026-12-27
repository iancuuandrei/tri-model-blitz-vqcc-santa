"""Export & lift GF(4) k x m outer-product leaves:
  1. Lift verified 11-T outer2x2_gf4 via GF(4^3) (5 pts) => BRAND NEW 55-T GF(2^12) (x*y, x*y^64)!!
     (BEATS OUR OWN WAVE-1 56-T WORLD RECORD!)
  2. Export outer3x2_gf4 (6x4->12, init 18T from 6*3), outer3x3_gf4 (6x6->18, init 27T), outer4x2_gf4 (8x4->16, init 24T)
     for immediate C++20 crushing -> every -1T on GF(4) leaf saves -14T on GF(2^12) & -33T on GF(2^24)!!"""
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout")
SEEDS = OUT / "seeds"
MOD12 = 0x1053

def par(x): return x.bit_count() & 1
def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r
def gf_pow(a, e, n, mod):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, n, mod)
        a = gf_mul(a, a, n, mod); e >>= 1
    return r
def fmul(a, b): return gf_mul(a, b, 12, MOD12)

M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
# Verified 3-T GF(4) mul: (a0+a1*w)(b0+b1*w) -> u,v,w in {1,2,3}
T3_GF4 = [(1, 1, 1), (2, 2, 3), (3, 3, 2)]  # check: (1,1)->1, (1,2)->2, (2,1)->2, (2,2)->3^2=1? Wait:
# Check T3_GF4 carefully!
# a0*b0: w=1; a1*b1: w=1^2=3? Wait: (a0+a1 w)(b0+b1 w) = (a0b0 + a1b1) + (a0b1 + a1b0 + a1b1) w
# (a0+a1)(b0+b1) = a0b0 + a0b1 + a1b0 + a1b1!
# So:
#   lo = a0b0 ^ a1b1
#   hi = (a0+a1)(b0+b1) ^ a0b0
# Therefore: (1,1) -> 1|2=3, (2,2) -> 1, (3,3) -> 2!
T3_GF4 = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
for a in range(4):
    for b in range(4):
        g = 0
        for u, v, w in T3_GF4:
            if par(u & a) and par(v & b): g ^= w
        assert g == M4[a][b]

# 1. Export k x m outer-product seeds over GF(4) seeded from Karatsuba 3*k*m (already connected!)
for k, m in [(3, 2), (3, 3), (4, 2)]:
    terms = []
    for i in range(k):
        for j in range(m):
            out_idx = i * m + j
            for u, v, w in T3_GF4:
                terms.append((u << (2 * i), v << (2 * j), w << (2 * out_idx)))
    # Verify on all (2k)*(2m) basis pairs
    for bi in range(2 * k):
        for bj in range(2 * m):
            ci, di = bi // 2, bi % 2
            cj, dj = bj // 2, bj % 2
            exp = M4[1 << di][1 << dj] << (2 * (ci * m + cj))
            got = 0
            for u, v, w in terms:
                if ((u >> bi) & 1) and ((v >> bj) & 1): got ^= w
            assert got == exp
    p = SEEDS / f"outer_{k}x{m}_gf4_{3*k*m}T.txt"
    with p.open("w") as f:
        f.write(f"{2*k} {2*m} {2*k*m} {len(terms)}\n")
        for u, v, w in terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED] outer_{k}x{m}_gf4: ({2*k}x{2*m}->{2*k*m}) init_R={len(terms)} ({3.0:.2f} T/mul)", flush=True)

# 2. LIFT 11-T outer2x2_gf4 via GF(4^3) (5 pts) => 55-T GF(2^12) (x*y, x*y^64)!! (BEATS WAVE-1 56-T WORLD RECORD!)
t11_lines = (OUT / "best_outer2x2_gf4_R11.txt").read_text().splitlines()
t11 = [tuple(int(tok, 16) for tok in ln.split()) for ln in t11_lines[1:12]]
assert len(t11) == 11
# Verify t11 computes (a*x, a*y, b*x, b*y) over GF(4)
for a in range(4):
    for b in range(4):
        for x in range(4):
            for y in range(4):
                ab = a | (b << 2); xy = x | (y << 2)
                g = 0
                for u, v, w in t11:
                    if par(u & ab) and par(v & xy): g ^= w
                exp = M4[a][x] | (M4[a][y] << 2) | (M4[b][x] << 4) | (M4[b][y] << 6)
                assert g == exp

# Build GF(2^12) = GF(64)[theta]/(theta^2 + theta + d) where GF(64) = GF(4^3)!
# Find GF(64) subfield of GF(2^12) (MOD12=0x1053): x^64 == x
# Find w4 in GF(2^12) with w4^2 + w4 + 1 = 0
w4 = next(z for z in range(2, 4096) if fmul(z, z) ^ z ^ 1 == 0)
emb4 = [0, 1, w4, 1 ^ w4]
# Find alpha in GF(64) \ GF(4) (alpha^64 == alpha, alpha^4 != alpha)
alpha6 = next(z for z in range(2, 4096) if gf_pow(z, 64, 12, MOD12) == z and gf_pow(z, 4, 12, MOD12) != z)
# Basis of GF(64) over GF(4): {1, alpha6, alpha6^2} -> 6 bits over GF(2)
a6p = [1, alpha6, fmul(alpha6, alpha6)]
# Find theta in GF(2^12) with theta^64 = theta + 1 (exists because Tr_{64/2} is surjective -> solve x^64 + x = 1? Wait:
# theta^64 = theta + 1 => theta^2 + theta = d in GF(64) with Tr_{64/2}(d) = 1! Even simpler: pick any s with s^64 + s != 0,
# then c = s^64 + s is in GF(64)*, so theta = s * c^{-1} satisfies theta^64 = (s + c) * c^{-1} = theta + 1!!)
s_any = next(z for z in range(2, 4096) if gf_pow(z, 64, 12, MOD12) != z)
c_diff = gf_pow(s_any, 64, 12, MOD12) ^ s_any
c_inv = gf_pow(c_diff, 4094, 12, MOD12)
theta = fmul(s_any, c_inv)
assert (gf_pow(theta, 64, 12, MOD12) ^ theta) == 1
d6 = fmul(theta, theta) ^ theta
assert gf_pow(d6, 64, 12, MOD12) == d6  # d6 is in GF(64)!

# Build 12-bit basis of GF(2^12): first 6 = GF(64) ({1, w4} x {1, a6, a6^2}), next 6 = theta * GF(64)!
cols12 = [fmul(emb4[1 << b], a6p[deg]) for deg in range(3) for b in range(2)] + \
         [fmul(theta, fmul(emb4[1 << b], a6p[deg])) for deg in range(3) for b in range(2)]
from terminal_jet_elliptic216 import gf2_inv_cols
inv12 = gf2_inv_cols(cols12, 12)
assert inv12 is not None

# Now express GF(64) mul as 5 GF(4) points (0, 1, 2, 3, inf) in {1, a6, a6^2} coordinates!
# Find minimal poly of a6 over GF(4): express a6^3 in {1, a6, a6^2}
a6_3 = fmul(a6p[2], alpha6)
# Compute coords of any element in GF(64) using inv12
def to_gf64_3(el):
    r = 0
    for bit in range(12):
        if (el >> bit) & 1: r ^= inv12[bit]
    assert (r >> 6) == 0
    return [r & 3, (r >> 2) & 3, (r >> 4) & 3]
c3 = to_gf64_3(a6_3)
# Reduction table of a6^0..a6^4 into {1, a6, a6^2}
red5 = [[1,0,0],[0,1,0],[0,0,1], c3]
a6_4 = fmul(a6_3, alpha6)
red5.append(to_gf64_3(a6_4))
# Invert 5x5 Vandermonde over GF(4) at pts (0, 1, 2, 3, inf)
pts5 = [0, 1, 2, 3, None]
EV5 = []
for pt in pts5:
    if pt is None: EV5.append([0,0,0,0,1])
    else:
        row = [1]
        for _ in range(4): row.append(M4[row[-1]][pt])
        EV5.append(row)
INV4 = [0, 1, 3, 2]
aug = [list(EV5[i]) + [1 if i == j else 0 for j in range(5)] for i in range(5)]
for col in range(5):
    p = next(i for i in range(col, 5) if aug[i][col] != 0)
    aug[col], aug[p] = aug[p], aug[col]
    ip = INV4[aug[col][col]]
    aug[col] = [M4[v][ip] for v in aug[col]]
    for i in range(5):
        if i != col and aug[i][col] != 0:
            fac = aug[i][col]
            for c in range(col, 10): aug[i][c] ^= M4[fac][aug[col][c]]
EV5_inv = [row[5:] for row in aug]

# At each of the 5 GF(4) points, we evaluate:
#   a(pt), b(pt) in GF(4) from x = a + b*theta
#   u(pt), v(pt) in GF(4) from y = u + v*theta
# Apply the 11-T outer2x2_gf4 leaf -> produces (a(pt)*u(pt), a(pt)*v(pt), b(pt)*u(pt), b(pt)*v(pt))!
# Reconstruct P00 = a*u, P01 = a*v, P10 = b*u, P11 = b*v in GF(64), then:
#   x * y      = (P00 ^ d6*P11) + (P01 ^ P10 ^ P11)*theta
#   x * y^64   = (P00 ^ P01 ^ d6*P11) + (P01 ^ P10)*theta   (since y^64 = (u+v) + v*theta!)
terms55 = []
for idx, pt in enumerate(pts5):
    u3 = [0,0,1] if pt is None else [1, pt, M4[pt][pt]]
    # Build 4 input rows (2 bits for a(pt), 2 bits for b(pt)) on 12-bit x!
    ab_rows = [0]*4
    for bit in range(12):
        xi = inv12[bit]
        va = 0; vb = 0
        for c in range(3):
            ca = (xi >> (2*c)) & 3
            cb = (xi >> (6 + 2*c)) & 3
            if ca and u3[c]: va ^= M4[ca][u3[c]]
            if cb and u3[c]: vb ^= M4[cb][u3[c]]
        if va & 1: ab_rows[0] |= (1 << bit)
        if va & 2: ab_rows[1] |= (1 << bit)
        if vb & 1: ab_rows[2] |= (1 << bit)
        if vb & 2: ab_rows[3] |= (1 << bit)
    # Output GF(64) weight element for this point idx:
    w3 = [0, 0, 0]
    for deg in range(5):
        coeff = EV5_inv[deg][idx]
        if coeff:
            for c in range(3): w3[c] ^= M4[coeff][red5[deg][c]]
    # Convert w3 (in GF(64)) and w3*w4 into 12-bit GF(2^12) elements!
    def from_gf64_3(vec3):
        r = 0
        for c in range(3):
            if vec3[c]: r ^= fmul(emb4[vec3[c]], a6p[c])
        return r
    W_base = [from_gf64_3(w3), from_gf64_3([M4[2][x] for x in w3])]  # for bit0 (=1) and bit1 (=w4) of each GF(4) output!
    # Map the 8 output bits of outer2x2_gf4 (P00:0..1, P01:2..3, P10:4..5, P11:6..7) into 24-bit (x*y | (x*y^64)<<12)!
    w_imgs = [0]*8
    for bit_k in range(2):
        wb = W_base[bit_k]
        wd6 = fmul(d6, wb)
        wth = fmul(theta, wb)
        # P00 -> x*y gets wb, x*y^64 gets wb
        w_imgs[0 + bit_k] = wb | (wb << 12)
        # P01 -> x*y gets wth, x*y^64 gets wb ^ wth
        w_imgs[2 + bit_k] = wth | ((wb ^ wth) << 12)
        # P10 -> x*y gets wth, x*y^64 gets wth
        w_imgs[4 + bit_k] = wth | (wth << 12)
        # P11 -> x*y gets wd6 ^ wth, x*y^64 gets wd6
        w_imgs[6 + bit_k] = (wd6 ^ wth) | (wd6 << 12)

    for lu, rv, wt in t11:
        U = 0; V = 0; W = 0
        for b in range(4):
            if (lu >> b) & 1: U ^= ab_rows[b]
            if (rv >> b) & 1: V ^= ab_rows[b]
        for b in range(8):
            if (wt >> b) & 1: W ^= w_imgs[b]
        if U and V and W:
            terms55.append((U, V, W))

assert len(terms55) == 55
# EXHAUSTIVE 144/144 BASIS CHECK!
for i in range(12):
    for j in range(12):
        g = 0
        for U, V, W in terms55:
            if ((U >> i) & 1) and ((V >> j) & 1): g ^= W
        exp = fmul(1 << i, 1 << j) | (fmul(1 << i, gf_pow(1 << j, 64, 12, MOD12)) << 12)
        assert g == exp, f"55T FAIL at ({i},{j})"
p55 = SEEDS / "pair12_xy_xy64_55T.txt"
with p55.open("w") as f:
    f.write(f"12 12 24 {len(terms55)}\n")
    for U, V, W in terms55: f.write(f"{U:x} {V:x} {W:x}\n")
print(f"\n*** NEW WORLD RECORD VERIFIED (144/144 basis): GF(2^12) (x*y, x*y^64) = 55 TOFFOLIS!! (BEATS WAVE-1 56T!) -> {p55.name} ***", flush=True)
