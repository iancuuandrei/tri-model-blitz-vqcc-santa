"""Check exact isomorphism of half_terms(a,j,kind), export TA/gf8/gf16 hex seeds, and audit converter costs."""
import sys, json
from pathlib import Path
import numpy as np

FUSION = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/fusion")
SRC = FUSION / "conf_build/dqi_source/src"
for p in [
    FUSION / "fixed_input/runs/20261119T020200Z-return-payments",
    SRC / "controller_work/work/round2/milestone152/source",
    SRC / "controller_work/night_c27/synthesis",
    SRC / "controller_work/after_c5/arithmetic_t",
]:
    sys.path.insert(0, str(p))

import kickmix as km
import aligned_native as AN
import aligned_wronskian as AW
from tower_inverse import kernel
from field_tensor import invert_binary_columns, apply_linear

OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/tensors")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Check whether half_terms(a, j, kind) has identical canonical (d, e) across (a, j, kind)!
# In aligned_wronskian.evaluate(t, z, n):
#   x, y = coords(z, z0, z1); u, v = coords(n, n0, n1)
#   d = (A+C)*x^2*u + (D+B)*y^2*v + B*(x+y)^2*(k*u+v) = z^2 * n
#   e = U*(x*u) + V*(y*v)
# Let u' = k*u. Then:
#   e' = (x*u', y*v)
#   d/B = ((A+C)/(k*B)) * x^2*u' + ((D+B)/B) * y^2*v + (x+y)^2*(u'+v)
# Wait: since B = sq1*n0, C = sq1*n1, k = C/B = n1/n0 (in F!), A = sq0*n0, D = sq0*n1 = k*A!
# So (A+C)/(k*B) = (sq0*n0 + k*sq1*n0)/(k*sq1*n0) = sq0/(k*sq1) + 1 = (A/C) + 1
# and (D+B)/B = k*(A/B) + 1!
# Wait: (A/B) = sq0/sq1 = (z0/z1)^2! Let s = z0/z1 in K, and k = n1/n0 in F!
# Check the ratio r_ratio = ((A+C)/(k*B)) / ((D+B)/B) and minimal poly of (A/B) in K!
print("=== Checking canonical parameters of aligned_wronskian ===")
for a, j, kind in [(6, 2, 'A'), (6, 2, 'B'), (7, 2, 'A'), (7, 3, 'B'), (10, 5, 'A')]:
    c = AN.make(a)
    t = c['t'][0 if kind == 'A' else j + 1]
    z0, z1, n0, n1, A, B, C, D, k, U, V = AW.geometry(t)
    s = AW.divide(z0, z1)
    # Check if (s^2) / k is constant or varies, and check trace of s
    s2 = AW.F.kmul(s, s)
    s2_over_k = AW.sc(s2, AW.M.inv(k))
    print(f"a={a:2d} j={j} {kind}: k={k:4d} z0/z1={s} (z0/z1)^2/k={s2_over_k} B={B}")

# 2. Export GF(8) (a*x, b*x) and GF(16) (a*x, b*x) in HEX!
k3 = kernel(3)
with open(OUT / "gf8_pair_12_hex.txt", "w") as f:
    f.write(f"3 6 6 {2*len(k3)}\n")
    for u, v, w in k3:
        f.write(f"{u:x} {v:x} {w:x}\n")
        f.write(f"{u:x} {v<<3:x} {w<<3:x}\n")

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

with open(OUT / "gf16_pair_18_hex.txt", "w") as f:
    f.write(f"4 8 8 {2*len(gf16_terms)}\n")
    for u, v, w in gf16_terms:
        f.write(f"{u:x} {v:x} {w:x}\n")
        f.write(f"{u:x} {v<<4:x} {w<<4:x}\n")

# 3. Export the 99+84=183-term GF(2^24) seed for the EXACT SAME tensor half_6_2_A!
# Verify it computes the EXACT same bilinear map as half_6_2_A_166_hex.txt!
import extension24_tensor as T24
t24 = T24.multiplication_tensor() # delta = T24.DELTA = 2048? check!
print("T24.DELTA =", T24.DELTA, "len(t24) =", len(t24))
# Build 183-term seed for half_6_2_A:
# In half_6_2_A: inputs are head (24-bit) and n (24-bit), outputs are (d, e) (48-bit):
#   d = (head_sq_in_aligned) -> let's get exact linear maps from half_6_2_A!
c = AN.make(6); t = c['t'][0]
z0, z1, n0, n1, A, B, C, D, k, U, V = AW.geometry(t)
def un(v): return v & 4095, v >> 12
def pack(x): return x[0] | (x[1] << 12)
def pull(m, cols): return sum((((m & x).bit_count() & 1) << i) for i, x in enumerate(cols))
# Actually in aligned_native.half_terms(6, 2, 'A'):
#   z = ksqrt(head), d = z^2 * n = head * n!! (Wait: ksqrt(head)^2 = head!)
#   Wait: let's check directly against body_6_2_A!
F12 = km.GF2Field(12)
k12 = kernel(12)
# Build d = head * n (using t24 directly, 99 terms!) and e = (x*u)*U + (y*v)*V (2*42 = 84 terms!)
# First check if d in half_6_2_A equals head * n!
AN.PAIR_FILE = FUSION / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"
body166 = AN.half_terms(6, 2, 'A', True)
def eval_terms(terms, hval, nval):
    out = 0
    for u, v, w in terms:
        if ((u & hval).bit_count() & 1) and ((v & nval).bit_count() & 1):
            out ^= w
    return out
# Test d part against head * n in K (delta=2048)
ok_d = True
for hi in range(24):
    for ni in range(24):
        got = eval_terms(body166, 1 << hi, 1 << ni) & 0xFFFFFF
        exp = pack(AW.F.kmul(un(1 << hi), un(1 << ni)))
        if got != exp:
            ok_d = False; break
print("Does half_6_2_A output d == head * n in GF(2^24) EXACTLY?", ok_d)
# Build 183-term seed for half_6_2_A (99 from t24 + 84 from (x*u)*U + (y*v)*V)
h_coords = [AW.coords(AW.F.ksqrt(un(1 << i)), z0, z1) for i in range(24)]
n_coords = [AW.coords(un(1 << i), n0, n1) for i in range(24)]
terms183 = []
for u, v, w in t24:
    terms183.append((u, v, w))
for idx, W in ((0, U), (1, V)):
    hcols = [x[idx] for x in h_coords]
    ncols = [x[idx] for x in n_coords]
    for lm, rm, out in k12:
        terms183.append((pull(lm, hcols), pull(rm, ncols), pack(AW.sc(W, out)) << 24))
# Verify terms183 == body166 on all 576 basis pairs!
match = True
for hi in range(24):
    for ni in range(24):
        if eval_terms(body166, 1 << hi, 1 << ni) != eval_terms(terms183, 1 << hi, 1 << ni):
            match = False; break
print("Does 183-term (99 + 84) seed MATCH body166 on all 576 basis pairs?", match)
if match:
    with open(OUT / "half_6_2_A_183_hex.txt", "w") as f:
        f.write(f"24 24 48 {len(terms183)}\n")
        for u, v, w in terms183:
            f.write(f"{u:x} {v:x} {w:x}\n")
print("ALL EXPORTED!")
