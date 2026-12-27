"""Quick 10s crush tests on:
  1. ab + cd in GF(16) (8x8->4, seed 18) -> if <=16, saves -22..-33 T on EVERY GF(2^24) s*V+a*U!
  2. Weighted dot n=3 in GF(4): (x0*y0+x1*y1+x2*y2, x1*y1+w*x2*y2) (6x6->4, seed 9) -> direct_cross apply_row!
  3. Weighted dot n=4 in GF(4): (sum xj*yj, x1*y1+w*x2*y2+w^2*x3*y3) (8x8->4, seed 12) -> direct_cross apply_row!
  4. K(2,3) in GF(4): 2 dots of 3-vector (a0*b0+a1*b1+a2*b2, a0*c0+a1*c1+a2*c2) (6x12->4, seed 18) -> fdots!
"""
import subprocess
from pathlib import Path

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def gf4_mul(x, y):
    x0, x1, y0, y1 = x&1, x>>1, y&1, y>>1
    return ((x0&y0)^(x1&y1)) | (((x0&y1)^(x1&y0)^(x1&y1))<<1)

# GF(4) 3-AND seed: (1,1,3), (2,2,1), (3,3,2)
GF4_3 = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
for x in range(4):
    for y in range(4):
        acc = 0
        for u, v, w in GF4_3:
            if ((x&u).bit_count()&1) & ((y&v).bit_count()&1): acc ^= w
        assert acc == gf4_mul(x, y)

# GF(16) 9-AND seed
w16 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
B = [1, w16, 2, mul16(w16, 2)]
def to_gf4_pair(x):
    for c in range(16):
        v = 0
        for i in range(4):
            if (c>>i)&1: v ^= B[i]
        if v == x: return c&3, c>>2
t2 = to_gf4_pair(mul16(2, 2))
coords = [to_gf4_pair(1<<i) for i in range(4)]
def from_gf4_pair(p0, p1):
    v = 0
    if p0&1: v ^= B[0]
    if p0&2: v ^= B[1]
    if p1&1: v ^= B[2]
    if p1&2: v ^= B[3]
    return v
GF16_9 = []
for ext_fn, out_fn in [
    (lambda c: c[0], lambda r: from_gf4_pair(r, r)),
    (lambda c: c[1], lambda r: from_gf4_pair(gf4_mul(t2[0], r), gf4_mul(t2[1]^1, r))),
    (lambda c: c[0]^c[1], lambda r: from_gf4_pair(0, r)),
]:
    m0 = sum(((ext_fn(coords[i])&1)<<i) for i in range(4))
    m1 = sum((((ext_fn(coords[i])>>1)&1)<<i) for i in range(4))
    m2 = m0 ^ m1
    GF16_9 += [(m0, m0, out_fn(3)), (m1, m1, out_fn(1)), (m2, m2, out_fn(2))]

out_dir = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors")
def write_seed(fn, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    (out_dir / fn).write_text("\n".join(lines) + "\n")

# 1. ab + cd in GF(16) (8x8->4, seed 18)
t1 = [(u, v, w) for u, v, w in GF16_9] + [(u<<4, v<<4, w) for u, v, w in GF16_9]
write_seed("dot2_gf16_18.txt", 8, 8, 4, t1)

# 2. Weighted dot n=3 in GF(4): out0 = x0y0 + x1y1 + x2y2, out1 = x1y1 + 2*x2y2
t2_terms = []
for j, wt in enumerate((0, 1, 2)):
    for u, v, w in GF4_3:
        out_w = w | (gf4_mul(wt, w) << 2)
        t2_terms.append((u << (2*j), v << (2*j), out_w))
write_seed("wdot3_gf4_9.txt", 6, 6, 4, t2_terms)

# 3. Weighted dot n=4 in GF(4): wt = (0, 1, 2, 3)
t3_terms = []
for j, wt in enumerate((0, 1, 2, 3)):
    for u, v, w in GF4_3:
        out_w = w | (gf4_mul(wt, w) << 2)
        t3_terms.append((u << (2*j), v << (2*j), out_w))
write_seed("wdot4_gf4_12.txt", 8, 8, 4, t3_terms)

# 4. K(2,3) in GF(4): a0..a2 (6 bits) x (b0..b2, c0..c2) (12 bits) -> (sum a_i b_i, sum a_i c_i) (4 bits)
t4_terms = []
for j in range(3):
    for u, v, w in GF4_3:
        t4_terms.append((u << (2*j), v << (2*j), w))
        t4_terms.append((u << (2*j), v << (6 + 2*j), w << 2))
write_seed("k23_gf4_18.txt", 6, 12, 4, t4_terms)

# 5. K(2,2) in GF(4): a0..a1 (4 bits) x (b0..b1, c0..c1) (8 bits) -> (sum a_i b_i, sum a_i c_i) (4 bits)
t5_terms = []
for j in range(2):
    for u, v, w in GF4_3:
        t5_terms.append((u << (2*j), v << (2*j), w))
        t5_terms.append((u << (2*j), v << (4 + 2*j), w << 2))
write_seed("k22_gf4_12.txt", 4, 8, 4, t5_terms)

exe = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"
for name, fn, secs in [
    ("dot2_gf16", "dot2_gf16_18.txt", "6"),
    ("wdot3_gf4", "wdot3_gf4_9.txt", "5"),
    ("wdot4_gf4", "wdot4_gf4_12.txt", "5"),
    ("k22_gf4", "k22_gf4_12.txt", "5"),
    ("k23_gf4", "k23_gf4_18.txt", "6"),
]:
    res = subprocess.run([exe, str(out_dir / fn), name, secs, str(out_dir), "77"], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if "NEW BEST" in line or "FINAL" in line:
            print(line)
