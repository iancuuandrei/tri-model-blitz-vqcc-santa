"""Test ALL high-ROI algebraic routes to break half166 (460 calls = 76,360 T) + JA/JB early nodes:
  1. pair_xy_xy2_gf16 (4x4->8, seed 18): if <=10 -> 5*10+18=68; if <=8 -> 5*8+18=58!
  2. pair_xy_xy2_gf64 (6x6->12, seed 30): if <=15 -> 3*15+15=60!
  3. t_half_gf8_from_gf64 (6x6->12, seeded from 15-AND GF(64) mul + 6 + 6 = 27 -> beat R=20!)
  4. t_half_gf16 (8x8->16, seeded from 24-AND GF(256) mul + 9 + 9 -> check if <= 22!)
  5. T_half_gf24_mixed183 (24x24->48, seeded from 99-T GF(2^24) mul + 42 + 42 = 183 -> beat 166!)
  6. JB_early (24x24->48, seeded from 99 + 99 = 198 -> crush <= 173 for 14 early calls!)
  7. JA_early (24x24->48, seeded from 99 + 84 = 183 -> crush <= 166 for 12 early calls!)
"""
import subprocess, sys
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors")
OUT.mkdir(exist_ok=True)
EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"

def write_seed(fn, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    (OUT / fn).write_text("\n".join(lines) + "\n")

def mul_poly(a, b, deg, mod):
    r = 0
    for i in range(deg):
        if (b >> i) & 1: r ^= a << i
    for i in range(2*deg - 2, deg - 1, -1):
        if (r >> i) & 1: r ^= mod << (i - deg)
    return r

def sq_adj(mask, deg, mod):
    out = 0
    for i in range(deg):
        if (mul_poly(1<<i, 1<<i, deg, mod) & mask).bit_count() & 1:
            out |= 1 << i
    return out

def gf4_mul(x, y):
    x0, x1, y0, y1 = x&1, x>>1, y&1, y>>1
    return ((x0&y0)^(x1&y1)) | (((x0&y1)^(x1&y0)^(x1&y1))<<1)

# --- 1. GF(16) (mod 19) 9-AND seed ---
w16 = next(x for x in range(2, 16) if (mul_poly(x, x, 4, 19) ^ x ^ 1) == 0)
B16 = [1, w16, 2, mul_poly(w16, 2, 4, 19)]
def to_gf4_pair(x):
    for c in range(16):
        v = 0
        for i in range(4):
            if (c>>i)&1: v ^= B16[i]
        if v == x: return c&3, c>>2
t2 = to_gf4_pair(mul_poly(2, 2, 4, 19))
c16 = [to_gf4_pair(1<<i) for i in range(4)]
def from_gf4_pair(p0, p1):
    v = 0
    if p0&1: v ^= B16[0]
    if p0&2: v ^= B16[1]
    if p1&1: v ^= B16[2]
    if p1&2: v ^= B16[3]
    return v
GF16_9 = []
for ext_fn, out_fn in [
    (lambda c: c[0], lambda r: from_gf4_pair(r, r)),
    (lambda c: c[1], lambda r: from_gf4_pair(gf4_mul(t2[0], r), gf4_mul(t2[1]^1, r))),
    (lambda c: c[0]^c[1], lambda r: from_gf4_pair(0, r)),
]:
    m0 = sum(((ext_fn(c16[i])&1)<<i) for i in range(4))
    m1 = sum((((ext_fn(c16[i])>>1)&1)<<i) for i in range(4))
    m2 = m0 ^ m1
    GF16_9 += [(m0, m0, out_fn(3)), (m1, m1, out_fn(1)), (m2, m2, out_fn(2))]

# pair_xy_xy2_gf16 (4x4->8)
p16 = [(u, v, w) for u, v, w in GF16_9] + [(u, sq_adj(v, 4, 19), w << 4) for u, v, w in GF16_9]
write_seed("pair_xy_xy2_gf16_18.txt", 4, 4, 8, p16)

# --- 2. GF(64) (mod 0x43 = x^6+x+1) 15-AND seed via 5 P^1(GF(4)) points ---
MOD64 = 0x43
w64 = next(x for x in range(2, 64) if (mul_poly(x, x, 6, MOD64) ^ x ^ 1) == 0)
t64 = 2
B64 = [1, w64, t64, mul_poly(w64, t64, 6, MOD64), mul_poly(t64, t64, 6, MOD64), mul_poly(w64, mul_poly(t64, t64, 6, MOD64), 6, MOD64)]
def to_poly64(x):
    for c in range(64):
        v = 0
        for i in range(6):
            if (c>>i)&1: v ^= B64[i]
        if v == x: return [(c>>(2*j))&3 for j in range(3)]
# Solve 15-AND GF(64) mul via 5 P^1(GF(4)) places
def gf4_pow(x, e):
    r = 1
    for _ in range(e): r = gf4_mul(r, x)
    return r
ev64 = []
for p in (0, 1, 2, 3, None):
    f0 = f1 = 0
    for bit in range(6):
        cs = to_poly64(1<<bit)
        val = cs[2] if p is None else (cs[0] ^ gf4_mul(cs[1], p) ^ gf4_mul(cs[2], gf4_pow(p, 2)))
        if val & 1: f0 |= 1 << bit
        if val >> 1: f1 |= 1 << bit
    ev64.append((f0, f1))
# Solve reconstruction W[0..9]
rows, rhs = [], []
for i in range(6):
    for j in range(6):
        r = 0
        for pidx, (f0, f1) in enumerate(ev64):
            ap = ((f0>>i)&1) | (((f1>>i)&1)<<1)
            bp = ((f0>>j)&1) | (((f1>>j)&1)<<1)
            ab = gf4_mul(ap, bp)
            if ab & 1: r |= 1 << (2*pidx)
            if ab >> 1: r |= 1 << (2*pidx+1)
        rows.append(r); rhs.append(mul_poly(1<<i, 1<<j, 6, MOD64))
piv = {}
for r, y in zip(rows, rhs):
    while r:
        p = r.bit_length()-1
        if p not in piv: piv[p] = (r, y); break
        r ^= piv[p][0]; y ^= piv[p][1]
W64 = [0]*10
for p in sorted(piv):
    r, y = piv[p]; rest = r ^ (1<<p)
    while rest:
        q = rest.bit_length()-1; y ^= W64[q]; rest ^= 1<<q
    W64[p] = y
GF64_15 = []
for pidx, (f0, f1) in enumerate(ev64):
    f2 = f0 ^ f1; w0, w1 = W64[2*pidx], W64[2*pidx+1]
    GF64_15 += [(f0, f0, w0^w1), (f1, f1, w0), (f2, f2, w1)]
# Verify GF64_15
for a in range(64):
    for b in range(64):
        acc = 0
        for u, v, w in GF64_15:
            if ((a&u).bit_count()&1) & ((b&v).bit_count()&1): acc ^= w
        assert acc == mul_poly(a, b, 6, MOD64)

p64 = [(u, v, w) for u, v, w in GF64_15] + [(u, sq_adj(v, 6, MOD64), w << 6) for u, v, w in GF64_15]
write_seed("pair_xy_xy2_gf64_30.txt", 6, 6, 12, p64)

# --- 3. t_half_gf8 seeded from 15-AND GF(64) mul + 6 + 6 = 27! ---
# Embed GF(8)^2 into GF(64) via h^2+h+1=0 over GF(8)
# Find GF(8) subfield in GF(64) (x^8 = x)
gf8_sub = [x for x in range(64) if mul_poly(mul_poly(mul_poly(x,x,6,MOD64),mul_poly(x,x,6,MOD64),6,MOD64), mul_poly(mul_poly(x,x,6,MOD64),mul_poly(x,x,6,MOD64),6,MOD64), 6, MOD64) == x]
# Find generator z of GF(8) with z^3+z+1=0 in gf8_sub:
def pow64(x, e):
    r = 1
    while e:
        if e&1: r = mul_poly(r, x, 6, MOD64)
        x = mul_poly(x, x, 6, MOD64); e >>= 1
    return r
z8 = next(x for x in range(2, 64) if (pow64(x, 3) ^ x ^ 1) == 0)
h64 = next(x for x in range(2, 64) if (mul_poly(x, x, 6, MOD64) ^ x ^ 1) == 0)
# Basis of GF(64) as GF(8)[h]: [1, z8, z8^2, h, z8*h, z8^2*h]
B8_64 = [1, z8, mul_poly(z8, z8, 6, MOD64), h64, mul_poly(z8, h64, 6, MOD64), mul_poly(mul_poly(z8, z8, 6, MOD64), h64, 6, MOD64)]
def pack_8to64(x6):
    r = 0
    for i in range(6):
        if (x6>>i)&1: r ^= B8_64[i]
    return r
inv_64to8 = {pack_8to64(i): i for i in range(64)}
assert len(inv_64to8) == 64
# Convert GF64_15 into GF(8)[h] basis for H^2 * N:
# H_sq = (h0^2, h1^2) -> in GF(64) coords: pack_8to64((sq8(h0)) | (sq8(h1)<<3))
def mul8(a, b): return mul_poly(a, b, 3, 11)
def lift_mask6(m, fn):
    return sum((((fn(1<<i) & m).bit_count() & 1) << i) for i in range(6))
def fn_Hsq(x):
    h0, h1 = x&7, x>>3
    return pack_8to64(mul8(h0, h0) | (mul8(h1, h1) << 3))
GF8_6 = [(1,1,7),(2,2,5),(4,4,1),(3,3,2),(5,5,4),(6,6,3)]
th8_27 = [(u, v, w) for u, v, w in GF8_6] + [(u<<3, v<<3, w<<3) for u, v, w in GF8_6]
for u, v, w in GF64_15:
    th8_27.append((lift_mask6(u, fn_Hsq), lift_mask6(v, pack_8to64), inv_64to8[w] << 6))
# Verify th8_27!
for h0 in range(8):
    for h1 in range(8):
        for n0 in range(8):
            for n1 in range(8):
                H = h0|(h1<<3); N = n0|(n1<<3)
                acc = 0
                for u, v, w in th8_27:
                    if ((H&u).bit_count()&1) & ((N&v).bit_count()&1): acc ^= w
                h0s, h1s = mul8(h0, h0), mul8(h1, h1)
                exp = mul8(h0, n0) | (mul8(h1, n1)<<3) | ((mul8(h0s, n0)^mul8(h1s, n1))<<6) | ((mul8(h0s, n1)^mul8(h1s, n0)^mul8(h1s, n1))<<9)
                assert acc == exp
write_seed("t_half_gf8_seed27.txt", 6, 6, 12, th8_27)

# --- 4. Run crush tests! ---
for name, fn, secs in [
    ("pair_xy_xy2_gf16", "pair_xy_xy2_gf16_18.txt", "6"),
    ("pair_xy_xy2_gf64", "pair_xy_xy2_gf64_30.txt", "12"),
    ("t_half_gf8_27", "t_half_gf8_seed27.txt", "10"),
]:
    res = subprocess.run([EXE, str(OUT / fn), name, secs, str(OUT), "2026"], capture_output=True, text=True)
    print(f"=== {name} ===")
    for line in res.stdout.splitlines():
        if "NEW BEST" in line or "FINAL" in line:
            print(line)
