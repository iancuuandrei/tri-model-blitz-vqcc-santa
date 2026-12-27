# SPDX-License-Identifier: Apache-2.0
"""Export clean-from-source GF(2) tensor seeds for unrestricted C++20/AVX-512 flip-graph crushing."""
import json
from pathlib import Path

ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b")
OUT = ROOT / "research_probes"
OUT.mkdir(exist_ok=True)

MC62 = json.loads((ROOT / r"stack\fixed_input\runs\20261119T020200Z-return-payments\minorcircuit_22187.json").read_text())["terms"]
assert len(MC62) == 62

# 1. sqpair_62: (x*y, x*y^2) in GF(2^12), 12 x 12 -> 24, R=62!
with (OUT / "sqpair_62.txt").open("w") as f:
    f.write(f"12 12 24 {len(MC62)}\n")
    for u, v, w in MC62:
        f.write(f"{u:x} {v:x} {w:x}\n")

# 2. aligned166_canon: 24 x 24 -> 48, R=166:
#    Inputs: left = (x, y) [24 bits], right = (u, v) [24 bits]
#    Outputs: [x*u (0..11), y*v (12..23), x^2*u + (x+y)^2*(u+v) (24..35), y^2*v + (x+y)^2*(u+v) (36..47)]
#    Build from 62-T (x*u, x^2*u) + 62-T (y*v, y^2*v) + 42-T GF(2^12) mul!
MOD12 = 0x1053
def mul12(a, b):
    r = 0
    for i in range(12):
        if (b >> i) & 1: r ^= a << i
    for i in range(22, 11, -1):
        if (r >> i) & 1: r ^= MOD12 << (i - 12)
    return r

def sq12(a): return mul12(a, a)
# Verify MC62 computes (x*y, x*y^2) -> swap (u, v) for (x*u, x^2*u)!
MC_X2 = [(v, u, w) for u, v, w in MC62]
for i in range(12):
    for j in range(12):
        got = 0
        for u, v, w in MC_X2:
            if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
        exp = mul12(1 << i, 1 << j) | (mul12(sq12(1 << i), 1 << j) << 12)
        assert got == exp, (i, j)

# Build clean 42-term GF(2^12) mul via 14-place GF(4) lift!
def mul4(a, b):
    r = 0
    for i in range(2):
        if (b >> i) & 1: r ^= a << i
    return r ^ 7 if r & 4 else r
def pow4(a, e):
    r = 1
    for _ in range(e): r = mul4(r, a)
    return r
def inv_gf2(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        p = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[p] = rows[p], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    return [r >> n for r in rows]

w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
for cand in range(2, 4096):
    bcols = []
    tp = 1
    for _ in range(6):
        bcols.extend([tp, mul12(w4, tp)])
        tp = mul12(tp, cand)
    try:
        to_poly = inv_gf2(bcols, 12); break
    except StopIteration:
        continue
def to_p4(x):
    c = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
    return [(c >> (2 * j)) & 3 for j in range(6)]
def mod_q(p, q0, q1):
    r = list(p)
    for d in range(len(r) - 1, 1, -1):
        c = r[d]
        if c: r[d - 1] ^= mul4(c, q1); r[d - 2] ^= mul4(c, q0); r[d] = 0
    return r[0], r[1]
q3 = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
      if not any((mul4(r, r) ^ mul4(q1, r) ^ q0) == 0 for r in range(4))][:3]
evf = []
for p in (0, 1, 2, 3, None):
    f0 = f1 = 0
    for bit in range(12):
        c = to_p4(1 << bit)
        val = c[5] if p is None else 0
        if p is not None:
            for j in range(6): val ^= mul4(c[j], pow4(p, j))
        if val & 1: f0 |= 1 << bit
        if val >> 1: f1 |= 1 << bit
    evf.append((f0, f1))
for q0, q1 in q3:
    for mode in (0, 1, 2):
        f0 = f1 = 0
        for bit in range(12):
            r0, r1 = mod_q(to_p4(1 << bit), q0, q1)
            val = r0 if mode == 0 else (r1 if mode == 1 else r0 ^ r1)
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        evf.append((f0, f1))
piv = {}
for i in range(12):
    for j in range(12):
        rv = 0
        for pi, (f0, f1) in enumerate(evf):
            ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
            bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
            ab = mul4(ap, bp)
            if ab & 1: rv |= 1 << (2 * pi)
            if ab >> 1: rv |= 1 << (2 * pi + 1)
        rh = mul12(1 << i, 1 << j)
        while rv:
            b = rv.bit_length() - 1
            if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
            else: piv[b] = (rv, rh); break
W = [0] * 28
for b in range(28):
    rv, rh = piv[b]
    for b2 in range(b):
        if (rv >> b2) & 1: rh ^= W[b2]
    W[b] = rh
MUL42 = []
for pi, (f0, f1) in enumerate(evf):
    w0, w1 = W[2 * pi], W[2 * pi + 1]
    MUL42.append((f0, f0, w0 ^ w1))
    MUL42.append((f1, f1, w0))
    MUL42.append((f0 ^ f1, f0 ^ f1, w1))
assert len(MUL42) == 42

# Assemble aligned166_canon!
# Pullback of sq12 on u-side: for form f on x^2, pull back to x -> sum(((f & sq12(1<<i)).bit_count()&1)<<i)
sq_cols = [sq12(1 << i) for i in range(12)]
def pull_sq(f): return sum((((f & sq_cols[i]).bit_count() & 1) << i) for i in range(12))

terms166 = []
# Block 1: (x*u -> bits 0..11, x^2*u -> bits 24..35)
for u, v, w in MC_X2:
    w_lo, w_hi = w & 4095, w >> 12
    terms166.append((u, v, w_lo | (w_hi << 24)))
# Block 2: (y*v -> bits 12..23, y^2*v -> bits 36..47)
for u, v, w in MC_X2:
    w_lo, w_hi = w & 4095, w >> 12
    terms166.append((u << 12, v << 12, (w_lo << 12) | (w_hi << 36)))
# Block 3: (x+y)^2 * (u+v) -> BOTH bits 24..35 AND bits 36..47!
for u, v, w in MUL42:
    us = pull_sq(u)
    terms166.append((us | (us << 12), v | (v << 12), (w << 24) | (w << 36)))
assert len(terms166) == 166
with (OUT / "aligned166_canon.txt").open("w") as f:
    f.write("24 24 48 166\n")
    for u, v, w in terms166:
        f.write(f"{u:x} {v:x} {w:x}\n")

print("Exported sqpair_62.txt (62) and aligned166_canon.txt (166) cleanly!")
