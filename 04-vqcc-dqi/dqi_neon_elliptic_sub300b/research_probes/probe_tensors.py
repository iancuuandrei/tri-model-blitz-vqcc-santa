"""Probe aligned_native half_terms (166T), T_A, T_B, and exact stage breakdown."""
import sys, json
from pathlib import Path
import numpy as np

FUSION = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/fusion")
sys.path.insert(0, str(FUSION / "fixed_input/runs/20261119T020200Z-return-payments"))
sys.path.insert(0, str(FUSION / "conf_build/dqi_source/src/controller_work/work/round2/milestone152/source"))
sys.path.insert(0, str(FUSION / "conf_build/dqi_source/src/controller_work/after_c5/arithmetic_t"))

import aligned_native as AN
AN.PAIR_FILE = FUSION / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"

OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/tensors")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Inspect aligned_native geometry across (a, j, kind)
for a, j, kind in [(6, 2, 'A'), (6, 2, 'B'), (7, 2, 'A'), (7, 3, 'B'), (10, 5, 'A')]:
    body = AN.half_terms(a, j, kind, True)
    c = AN.make(a)
    t = c['t'][0 if kind == 'A' else j + 1]
    z0, z1, n0, n1, A, B, C, D, k, U, V = AN.geometry(t)
    print(f"a={a} j={j} kind={kind}: len(body)={len(body)} k={k} A={A} B={B} C={C} D={D} U={U} V={V}")

# 2. Export the canonical 5-output (24x24 -> 60) AND 4-output (24x24 -> 48) aligned_native tensor
# Canonical inputs: h = (h0, h1) [24 bits], n = (n0, n1) [24 bits]
# Output of half_terms(6, 2, 'A'): 48 bits (d[0..23], e[24..47])
body_6_2_A = AN.half_terms(6, 2, 'A', True)
with open(OUT / "half_6_2_A_166.txt", "w") as f:
    f.write(f"24 24 48 {len(body_6_2_A)}\n")
    for u, v, w in body_6_2_A:
        f.write(f"{u} {v} {w}\n")

# 3. Also export canonical T_A(h, n) = (h*n, sqrt(h_hi)*n) [24x24->48], naive 183 terms
import kickmix as km
from tower_inverse import kernel
import gf24_nested_norm as GF24
F12 = km.GF2Field(12)
t24 = GF24.tensor24(2048)
k12 = kernel(12)
# sqrt(1<<j) in F12:
def sq12(x): return F12.mul(x, x)
def sqrt12(x): return F12.pow(x, 2048) if x else 0
sqrt_cols = [sqrt12(1 << j) for j in range(12)]
def pull12(m, cols): return sum((((m & x).bit_count() & 1) << i) for i, x in enumerate(cols))

ta_terms = []
# d = h * n (99 terms) -> bits 0..23
for u, v, w in t24:
    ta_terms.append((u, v, w))
# e_lo = sqrt(h_hi) * n_lo (42 terms) -> bits 24..35
# e_hi = sqrt(h_hi) * n_hi (42 terms) -> bits 36..47
for u, v, w in k12:
    uh = pull12(u, sqrt_cols) << 12
    ta_terms.append((uh, v, w << 24))
    ta_terms.append((uh, v << 12, w << 36))
with open(OUT / "TA_universal_183.txt", "w") as f:
    f.write(f"24 24 48 {len(ta_terms)}\n")
    for u, v, w in ta_terms:
        f.write(f"{u} {v} {w}\n")

# 4. Export GF(8) (a*x, b*x) [3x6->6, 12 terms] and GF(16) (a*x, b*x) [4x8->8, 18 terms]
F3 = km.GF2Field(3)
k3 = kernel(3)
with open(OUT / "gf8_pair_12.txt", "w") as f:
    f.write(f"3 6 6 {2*len(k3)}\n")
    for u, v, w in k3:
        f.write(f"{u} {v} {w}\n")
        f.write(f"{u} {v << 3} {w << 3}\n")

# GF(16) standard 9-term mul (from terminal_jet_tensor)
sys.path.insert(0, str(FUSION / "fixed_input/runs/20261119T035200Z-dqi-split-finish"))
import terminal_jet_tensor as TJT
# build 9-term GF(16) mul directly
F4 = km.GF2Field(4)
def small_mul(a, b): return F4.mul(a, b)
# Karatsuba over GF(4) in GF(16):
w4 = next(z for z in range(2, 16) if F4.mul(z, z) ^ z ^ 1 == 0)
h4 = next(z for z in range(2, 16) if F4.mul(z, z) ^ z ^ w4 == 0)
base = [1, w4, h4, F4.mul(w4, h4)]
# inverse of base
from field_tensor import invert_binary_columns, apply_linear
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
for a in range(16):
    for b in range(16):
        val = 0
        for u, v, wt in gf16_terms:
            if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1):
                val ^= wt
        assert val == F4.mul(a, b)
with open(OUT / "gf16_pair_18.txt", "w") as f:
    f.write(f"4 8 8 {2*len(gf16_terms)}\n")
    for u, v, w in gf16_terms:
        f.write(f"{u} {v} {w}\n")
        f.write(f"{u} {v << 4} {w << 4}\n")

print("Exported all probe tensors cleanly!")
