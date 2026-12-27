"""Fast C++20/AVX-512 crush experiments on the highest-ROI DQI tensors:
  1. GF(8) pair (x*y, x*y^2) (3x3->6, seed 12 -> check if <= 8!)
  2. GF(8) K(2,2) (6x6->12, seed 24 -> check if <= 21! 21*7 = 147 T vs 154 T!)
  3. GF(8) K(2,3) (6x9->18, seed 36 -> check if <= 32! 32*7 = 224 T vs 252 T!)
  4. GF(8) T_half (6x6->12: h0*n0, h1*n1, H^2*N in GF(64), seed 26 -> check if <= 20!)
  5. GF(2^24) JB (24x24->48: Z*n, (Z^2 + c*Z_hi^2)*n, seed 198 -> crush <= 173!)
  6. GF(2^24) JA (24x24->48: (c0+a*c1)*n, sqrt(c1)*n, seed 183 -> crush <= 166!)
  7. GF(2^24) T_half_mixed (24x24->48: H^2*N + (h0*n0, h1*n1) from 99+84=183 MIXED seed!)
"""
import subprocess
from pathlib import Path
import numpy as np

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors")
OUT.mkdir(exist_ok=True)
EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"

# --- GF(8) = GF(2)[z]/(z^3 + z + 1), mod 11 ---
def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

# 6-AND Karatsuba seed for GF(8) mul:
# a*b = (a0b0) + (a0b1+a1b0)z + (a0b2+a1b1+a2b0)z^2 + (a1b2+a2b1)z^3 + (a2b2)z^4 mod (z^3+z+1)
# z^3 = z+1, z^4 = z^2+z
# Using m0=a0b0, m1=a1b1, m2=a2b2, m01=(a0^a1)(b0^b1), m02=(a0^a2)(b0^b2), m12=(a1^a2)(b1^b2):
# c0 = m0 ^ (m12 ^ m1 ^ m2) = m0 ^ m1 ^ m2 ^ m12
# c1 = (m01 ^ m0 ^ m1) ^ (m12 ^ m1 ^ m2) ^ m2 = m0 ^ m01 ^ m12
# c2 = (m02 ^ m0 ^ m2) ^ m1 ^ m2 = m0 ^ m1 ^ m02
GF8_6 = [
    (1, 1, 7),  # m0 -> c0, c1, c2
    (2, 2, 5),  # m1 -> c0, c2
    (4, 4, 1),  # m2 -> c0
    (3, 3, 2),  # m01 -> c1
    (5, 5, 4),  # m02 -> c2
    (6, 6, 3),  # m12 -> c0, c1
]
for a in range(8):
    for b in range(8):
        acc = 0
        for u, v, w in GF8_6:
            if ((a&u).bit_count()&1) & ((b&v).bit_count()&1): acc ^= w
        assert acc == mul8(a, b), (a, b, acc, mul8(a, b))

def sq8_adj(mask):
    out = 0
    for i in range(3):
        if (mul8(1<<i, 1<<i) & mask).bit_count() & 1: out |= 1 << i
    return out

def write_seed(fn, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    (OUT / fn).write_text("\n".join(lines) + "\n")

# 1. GF(8) pair (x*y, x*y^2): 3x3->6
t_p8 = [(u, v, w) for u, v, w in GF8_6] + [(u, sq8_adj(v), w << 3) for u, v, w in GF8_6]
write_seed("pair_xy_xy2_gf8_12.txt", 3, 3, 6, t_p8)

# 2. GF(8) K(2,2): (a0, a1) x (b0, b1) -> 4 products (6x6->12)
t_k22 = []
for i in range(2):
    for j in range(2):
        for u, v, w in GF8_6:
            t_k22.append((u << (3*i), v << (3*j), w << (3*(2*i+j))))
write_seed("outer2x2_gf8_24.txt", 6, 6, 12, t_k22)

# 3. GF(8) K(2,3): (a0, a1) x (b0, b1, b2) -> 6 products (6x9->18)
t_k23 = []
for i in range(2):
    for j in range(3):
        for u, v, w in GF8_6:
            t_k23.append((u << (3*i), v << (3*j), w << (3*(3*i+j))))
write_seed("outer2x3_gf8_36.txt", 6, 9, 18, t_k23)

# 4. GF(8) T_half: (h0, h1) x (n0, n1) -> (h0*n0, h1*n1, h0^2*n0 + h1^2*n1, h0^2*n1 + h1^2*n0 + h1^2*n1) (6x6->12)
# delta = 1 (h^2 + h + 1 irreducible over GF(8))
t_th8 = []
for u, v, w in GF8_6:
    us = sq8_adj(u)
    t_th8.append((u, v, w))                                         # h0*n0 -> out0
    t_th8.append((u << 3, v << 3, w << 3))                          # h1*n1 -> out1
    t_th8.append((us, v, (w << 6) | (w << 9)))                      # h0^2*n0 -> out2, out3
    t_th8.append((us << 3, v << 3, w << 6))                         # h1^2*n1 -> out2
    t_th8.append((us ^ (us << 3), v ^ (v << 3), w << 9))            # (h0^2+h1^2)(n0+n1) -> out3 (Wait: cancels h0^2*n0 -> need out3 = h0^2*n1 + h1^2*n0 + h1^2*n1)
# Fix Karatsuba signs for (h0^2*n0 + h1^2*n1, h0^2*n1 + h1^2*n0 + h1^2*n1):
# out2 = h0^2*n0 + h1^2*n1
# out3 = (h0^2+h1^2)(n0+n1) + h0^2*n0
t_th8 = []
for u, v, w in GF8_6:
    us = sq8_adj(u)
    t_th8.append((u, v, w))                                         # h0*n0 -> out0
    t_th8.append((u << 3, v << 3, w << 3))                          # h1*n1 -> out1
    t_th8.append((us, v, (w << 6) | (w << 9)))                      # h0^2*n0 -> out2 ^ out3
    t_th8.append((us << 3, v << 3, w << 6))                         # h1^2*n1 -> out2
    t_th8.append((us ^ (us << 3), v ^ (v << 3), w << 9))            # (h0^2+h1^2)(n0+n1) -> out3
# Verify t_th8!
for h0 in range(8):
    for h1 in range(8):
        for n0 in range(8):
            for n1 in range(8):
                H = h0 | (h1 << 3); N = n0 | (n1 << 3)
                acc = 0
                for u, v, w in t_th8:
                    if ((H&u).bit_count()&1) & ((N&v).bit_count()&1): acc ^= w
                h0s, h1s = mul8(h0, h0), mul8(h1, h1)
                exp = mul8(h0, n0) | (mul8(h1, n1)<<3) | ((mul8(h0s, n0)^mul8(h1s, n1))<<6) | ((mul8(h0s, n1)^mul8(h1s, n0)^mul8(h1s, n1))<<9)
                assert acc == exp
write_seed("t_half_gf8_30.txt", 6, 6, 12, t_th8)

# 5. GF(8) K(2,3) fdots: (a0, a1, a2) x (b0,b1,b2, c0,c1,c2) -> (sum a_i b_i, sum a_i c_i) (9x18->6)
t_fd23 = []
for j in range(3):
    for u, v, w in GF8_6:
        t_fd23.append((u << (3*j), v << (3*j), w))
        t_fd23.append((u << (3*j), v << (9 + 3*j), w << 3))
write_seed("fdots23_gf8_36.txt", 9, 18, 6, t_fd23)

for name, fn, secs in [
    ("pair_xy_xy2_gf8", "pair_xy_xy2_gf8_12.txt", "5"),
    ("outer2x2_gf8", "outer2x2_gf8_24.txt", "6"),
    ("outer2x3_gf8", "outer2x3_gf8_36.txt", "8"),
    ("t_half_gf8", "t_half_gf8_30.txt", "8"),
    ("fdots23_gf8", "fdots23_gf8_36.txt", "8"),
]:
    res = subprocess.run([EXE, str(OUT / fn), name, secs, str(OUT), "101"], capture_output=True, text=True)
    print(f"=== {name} ===")
    for line in res.stdout.splitlines():
        if "NEW BEST" in line or "FINAL" in line:
            print(line)
