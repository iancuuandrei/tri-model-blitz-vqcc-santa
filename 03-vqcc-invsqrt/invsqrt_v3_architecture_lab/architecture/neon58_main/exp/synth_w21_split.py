# SPDX-License-Identifier: Apache-2.0
"""Explore optimal decompositions of w21(v0..6, w20) to beat 11.25 T (aiming for <= 8-9 T)."""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from prefix import solve
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank
from exp.synth_w21_fast import find_best_hidden_quad, eval_aff

v, u, R, S = get_expanded_prefix()
vbits = [(v >> i) & 1 for i in range(7)]
pts, y = truth_table(vbits + [S[11]], S[12])
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}

def min_deg_pts(spts, sy, n):
    yt = sum(int(sy[i]) << i for i in range(len(spts)))
    cols = []
    for deg in range(n + 1):
        for comb in itertools.combinations(range(n), deg):
            m = sum(1 << j for j in comb)
            c = 0
            for i, z in enumerate(spts):
                if (int(z) & m) == m: c |= 1 << i
            cols.append(c)
        if solve(cols, yt) is not None:
            return deg
    return -1

# 1. Check degree & cost of EVERY 2-quadrant union and 3-quadrant union!
print("=== Unions of quadrants (v6, v5) ===")
for mask in range(1, 16):
    qs = [q for q in range(4) if (mask >> q) & 1]
    if len(qs) < 2: continue
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) in qs:
            spts.append(vi | (a << 7)); sy.append(val)
    spts, sy = np.array(spts), np.array(sy)
    md = min_deg_pts(spts, sy, 8)
    print(f"  qs={qs} (care={len(spts):3d}): min_deg={md}")

# 2. Check ALL 2-way splits by single variable or pair XOR (v0..6, w20)!
print("\n=== Best 1-bit linear splits L(v0..6) of w21 ===")
best_splits = []
for m in range(1, 128):
    s0_p, s0_y, s1_p, s1_y = [], [], [], []
    for (vi, a), val in tab.items():
        par = (vi & m).bit_count() & 1
        z = vi | (a << 7)
        if par == 0: s0_p.append(z); s0_y.append(val)
        else: s1_p.append(z); s1_y.append(val)
    # Check min_deg on both halves (drop one variable in support of m -> 7 vars!)
    piv = (m & -m).bit_length() - 1
    def compress(ps):
        out = []
        for z in ps:
            lo = z & ((1 << piv) - 1)
            hi = z >> (piv + 1)
            out.append(lo | (hi << piv))
        return np.array(out, dtype=np.int64)
    d0 = min_deg_pts(compress(s0_p), np.array(s0_y), 7)
    d1 = min_deg_pts(compress(s1_p), np.array(s1_y), 7)
    best_splits.append((d0 + d1, max(d0, d1), m, d0, len(s0_p), d1, len(s1_p)))
best_splits.sort()
for item in best_splits[:8]:
    print(f"  mask={item[2]:07b}: deg=({item[3]},{item[5]}), care=({item[4]},{item[6]})")

# 3. Synthesize EXACT minimal circuits for:
#    - Q10 (already 1 T!)
#    - Q01 ^ Q10 (already 2 T!)
#    - Q11 ^ Q10 (check if choosing a DIFFERENT Q10_poly — Wait: Q10 had 0 nulls on quadratic, what about adding 1 linear/quad?)
#    - Actually: check Q01 U Q10 (93 pts, 7 vars) and Q10 U Q11 (85 pts, 7 vars) and Q01 U Q11 (90 pts, 7 vars)!
#    WAIT A SECOND! Check Q01 U Q10 U Q11 with Q10_poly subtracted!!
#    Let's check the EXACT min_deg of (w21 ^ Q10_poly) on Q01 U Q10 U Q11!
print("\n=== Check (w21 ^ Q10_poly) on EVERY subset of quadrants! ===")
qdata = {}
for q in range(4):
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) == q:
            spts.append((vi & 31) | (a << 5)); sy.append(val)
    qdata[q] = (np.array(spts), np.array(sy))

# Q10_poly = v2 ^ v3 ^ v4 ^ v1*v3 ^ v1*w20 ^ v3*w20
def q10_val(vi, a):
    v1, v2, v3, v4 = (vi>>1)&1, (vi>>2)&1, (vi>>3)&1, (vi>>4)&1
    return v2 ^ v3 ^ v4 ^ (v1 & v3) ^ (v1 & a) ^ (v3 & a)

# Check if Q11 ^ Q10_poly has a 2-T circuit, or check Q01 ^ Q11!
for name, qs in [
    ("Q01 U Q10", [1, 2]),
    ("Q10 U Q11", [2, 3]),
    ("Q01 U Q11", [1, 3]),
    ("Q01 U Q10 U Q11", [1, 2, 3]),
]:
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) in qs:
            spts.append(vi | (a << 7)); sy.append(val ^ q10_val(vi, a))
    spts, sy = np.array(spts), np.array(sy)
    md = min_deg_pts(spts, sy, 8)
    print(f"  (w21^Q10) on {name:18s} (care={len(spts):3d}): min_deg={md}")

# 4. CHECK A BRILLIANT IDEA: Can we compute w21 with a SMALL 3-bit or 4-bit ARITHMETIC / PIECEWISE QUADRATIC?
# Wait: look at Q10, Q01, Q11, O000, O001! Let's print the EXACT circuits we already have for ALL FIVE!
print("\n=== Exact minimal circuits for Q01^Q10, Q11, Q11^Q10, O000, O001 ===")
def eval_quad_from_sol(bsol, dd, pairs, names):
    terms = []
    if bsol & 1: terms.append("1")
    for i in range(dd):
        if (bsol >> (1 + i)) & 1: terms.append(names[i])
    for idx, (i, j) in enumerate(pairs):
        if (bsol >> (1 + dd + idx)) & 1: terms.append(f"{names[i]}*{names[j]}")
    return " ^ ".join(terms)

def fmt_m(m, names):
    t = (["1"] if m & 1 else []) + [names[j] for j in range(len(names)) if (m >> (j + 1)) & 1]
    return "(" + "^".join(t) + ")"

qnames6 = ["v0", "v1", "v2", "v3", "v4", "w20"]
for label, q, sub_q10 in [("Q01^Q10", 1, True), ("Q11 raw", 3, False), ("Q11^Q10", 3, True)]:
    spts, sy = qdata[q]
    if sub_q10:
        sy = np.array([int(sy[i]) ^ q10_val(int(spts[i]) & 31, (int(spts[i]) >> 5) & 1) for i in range(len(spts))])
    res = find_best_hidden_quad(label, spts, sy, 6, max_hidden=1, trials=5000, seed=42)
    if res:
        tot, h, rk, gs, bsol, dd, pairs = res
        nms = qnames6 + [f"h{k}" for k in range(h)]
        gstr = ", ".join(f"h{k}={fmt_m(a,qnames6)}&{fmt_m(b,qnames6)}" for k, (a, b) in enumerate(gs))
        print(f"  {label:10s}: {tot} T (h={h}, rk={rk}) | {gstr} | {eval_quad_from_sol(bsol, dd, pairs, nms)}")
