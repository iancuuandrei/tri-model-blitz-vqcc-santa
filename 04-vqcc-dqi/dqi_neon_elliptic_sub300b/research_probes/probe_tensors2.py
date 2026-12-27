"""Check isomorphism of aligned_native half_terms across (a,j,kind) + export TA, gf8, gf16."""
import sys
from pathlib import Path
import numpy as np

FUSION = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/fusion")
sys.path.insert(0, str(FUSION / "fixed_input/runs/20261119T020200Z-return-payments"))
sys.path.insert(0, str(FUSION / "conf_build/dqi_source/src/controller_work/work/round2/milestone152/source"))
sys.path.insert(0, str(FUSION / "conf_build/dqi_source/src/controller_work/night_c27/synthesis"))
sys.path.insert(0, str(FUSION / "conf_build/dqi_source/src/controller_work/after_c5/arithmetic_t"))

import kickmix as km
import aligned_native as AN
import aligned_wronskian as AW
from tower_inverse import kernel
from field_tensor import invert_binary_columns
import gf24_nested_norm as GF24

OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/tensors")
OUT.mkdir(parents=True, exist_ok=True)

F12 = km.GF2Field(12)
t24 = GF24.tensor24(2048)
k12 = kernel(12)

def sqrt12(x): return F12.pow(x, 2048) if x else 0
sqrt_cols = [sqrt12(1 << j) for j in range(12)]
def pull12(m, cols): return sum((((m & x).bit_count() & 1) << i) for i, x in enumerate(cols))

# Check universal canonical form of aligned_native half_terms!
# In aligned_native:
#   e = (h0 * n0) * U + (h1 * n1) * V
#   d = (h0^2 * n0) * (A+C) + (h1^2 * n1) * (D+B) + ((h0+h1)^2 * (k*n0 + n1)) * B
# Notice in K = GF(2^24), (A+C), (D+B), B are elements of K!
# Check the ratios (k^{-1}(A+C)/B) and ((D+B)/B) across different (a,j,kind)!
for a, j, kind in [(6, 2, 'A'), (6, 2, 'B'), (7, 2, 'A'), (7, 3, 'B'), (10, 5, 'A'), (15, 7, 'B')]:
    c = AN.make(a)
    t = c['t'][0 if kind == 'A' else j + 1]
    z0, z1, n0, n1, A, B, C, D, k, U, V = AW.geometry(t)
    # K-ratio r1 = k^{-1} * (A+C) / B, r2 = (D+B) / B
    ki = AW.M.inv(k)
    r1 = AW.divide(AW.sc(AW.plus(A, C), ki), B)
    r2 = AW.divide(AW.plus(D, B), B)
    # Also check A/B, C/B, D/B
    rA = AW.divide(A, B)
    rC = AW.divide(C, B)
    rD = AW.divide(D, B)
    print(f"a={a:2d} j={j} {kind}: k={k:4d} r1={r1} r2={r2} rA={rA} rC={rC} rD={rD}")

# Export TA_universal_183.txt
ta_terms = []
for u, v, w in t24:
    ta_terms.append((u, v, w))
for u, v, w in k12:
    uh = pull12(u, sqrt_cols) << 12
    ta_terms.append((uh, v, w << 24))
    ta_terms.append((uh, v << 12, w << 36))
with open(OUT / "TA_universal_183.txt", "w") as f:
    f.write(f"24 24 48 {len(ta_terms)}\n")
    for u, v, w in ta_terms:
        f.write(f"{u} {v} {w}\n")

# Export GF(8) (a*x, b*x) and GF(16) (a*x, b*x)
k3 = kernel(3)
with open(OUT / "gf8_pair_12.txt", "w") as f:
    f.write(f"3 6 6 {2*len(k3)}\n")
    for u, v, w in k3:
        f.write(f"{u} {v} {w}\n")
        f.write(f"{u} {v << 3} {w << 3}\n")

F4 = km.GF2Field(4)
w4 = next(z for z in range(2, 16) if F4.mul(z, z) ^ z ^ 1 == 0)
h4 = next(z for z in range(2, 16) if F4.mul(z, z) ^ z ^ w4 == 0)
base = [1, w4, h4, F4.mul(w4, h4)]
chg = invert_binary_columns(base)
gf16_terms = []
selectors = ((1, 2), (4, 8), (5, 10))
tuples = [(i, j) for i, j in selectors for i, j in ((i, i), (j, j), (i ^ j, i ^ j))]
for gi, (lm, rm) in enumerate(tuples):
    def inner(z):
        aa, bb, cc = (int(gi == n + z) for n in range(3))
        return aa ^ bb ^ ((aa ^ cc) << 1)
    e0, e1, es = inner(0), inner(3), inner(6)
    wt = F4.mul(e0 & 1, 1) ^ F4.mul((e0 >> 1) & 1, w4)
    hi = F4.mul(e1 & 1, 1) ^ F4.mul((e1 >> 1) & 1, w4)
    mix = F4.mul(es & 1, 1) ^ F4.mul((es >> 1) & 1, w4)
    wt ^= F4.mul(w4, hi) ^ F4.mul(h4, mix ^ ((e0 & 1) ^ F4.mul((e0 >> 1) & 1, w4)))
    u = 0
    for i in range(4):
        if lm >> i & 1: u ^= chg[i]
    v = 0
    for i in range(4):
        if rm >> i & 1: v ^= chg[i]
    gf16_terms.append((u, v, wt))
with open(OUT / "gf16_pair_18.txt", "w") as f:
    f.write(f"4 8 8 {2*len(gf16_terms)}\n")
    for u, v, w in gf16_terms:
        f.write(f"{u} {v} {w}\n")
        f.write(f"{u} {v << 4} {w << 4}\n")

print("DONE!")
