# SPDX-License-Identifier: Apache-2.0
"""Structured synthesis of w21(v0..6, w20): check quadrant/octant circuits, ANF structure,
and exact/hybrid 6..9 Toffoli reversible implementations on 3 clean ancillas."""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from prefix import solve
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank, symp_rank

v, u, R, S = get_expanded_prefix()
vbits = [(v >> i) & 1 for i in range(7)]
pts, y = truth_table(vbits + [S[11]], S[12])
ones, xs, yt = bitvecs(pts, y, 8)
# xs[0..6] = v0..v6, xs[7] = w20

print("=== 1. Check exact symplectic rank of EVERY octant (v6,v5,v4) and quadrant (v6,v5) ===")
for name, bits_sel, n_sub in [("quadrant (v6,v5)", (5, 6), 6), ("octant (v6,v5,v4)", (4, 5, 6), 5)]:
    print(f"\n--- {name} ---")
    for idx in range(1 << len(bits_sel)):
        mask_idx = [r for r, z in enumerate(pts) if all(((int(z) >> b) & 1) == ((idx >> j) & 1) for j, b in enumerate(bits_sel))]
        sub_pts = np.array([ (int(pts[r]) & ((1 << (n_sub - 1)) - 1)) | (((int(pts[r]) >> 7) & 1) << (n_sub - 1)) for r in mask_idx ], dtype=np.int64)
        sub_y = np.array([y[r] for r in mask_idx], dtype=np.int64)
        o_s, x_s, yt_s = bitvecs(sub_pts, sub_y, n_sub)
        ok, sol, nn = gf2_quad_check(o_s, x_s, yt_s)
        if ok:
            rk, bsol, dd, pairs = minimize_symp_rank(sol, max_null_enum=12)
            print(f"  {idx:0{len(bits_sel)}b}: care={len(sub_pts):2d}, QUADRATIC rank={rk} (nulls={nn})")
        else:
            # Find 1 hidden AND that makes it quadratic!
            best = (99, None)
            # Test all pairs of single vars + small sums
            cands = []
            # All 2-variable products and simple affine products
            for a in range(1, 1 << n_sub):
                if a.bit_count() > 2: continue
                va = 0
                for j in range(n_sub):
                    if (a >> j) & 1: va ^= x_s[j]
                for ca in (0, 1):
                    vaf = va ^ (o_s if ca else 0)
                    for b in range(a + 1, 1 << n_sub):
                        if b.bit_count() > 2: continue
                        vb = 0
                        for j in range(n_sub):
                            if (b >> j) & 1: vb ^= x_s[j]
                        for cb in (0, 1):
                            g = vaf & (vb ^ (o_s if cb else 0))
                            ok1, sol1, _ = gf2_quad_check(o_s, x_s + [g], yt_s)
                            if ok1:
                                rk1, _, _, _ = minimize_symp_rank(sol1, max_null_enum=10)
                                if 1 + rk1 < best[0]:
                                    best = (1 + rk1, (a, ca, b, cb, rk1))
                                    if best[0] <= 2:
                                        break
                        if best[0] <= 2: break
                    if best[0] <= 2: break
                if best[0] <= 2: break
            if best[0] < 99:
                print(f"  {idx:0{len(bits_sel)}b}: care={len(sub_pts):2d}, 1-hidden -> total {best[0]} T (rk={best[1][-1]})")
            else:
                print(f"  {idx:0{len(bits_sel)}b}: care={len(sub_pts):2d}, NOT quadratic with 1 sparse hidden AND")

print("\n=== 2. Check exact arithmetic reciprocal / polynomial approximation of w21 ===")
# Remember: w21 = S[12], where Q_11 = floor((2^27 + U) / (d * 2^11)).
# Let's check what 7-bit -> 8-bit integer value M(v) = floor(2^16 / (257 + 2v)) looks like!
# Actually, let's check the EXACT minimum-AND synthesis of a 7-bit -> 2-bit function (f0(v), f1(v))!
# Wait: w21(v, w20) = f0(v) ^ (f1(v) & w20)!
# Notice: if we compute f0(v) and f1(v) using shared ANDs on v0..v6, then:
#   reg[22] ^= f0(v)
#   reg[22] ^= f1(v) & w20  (1 CCX if f1 is on a wire, or directly if f1 is linear!)
# Even better: check if (v6&v5), (v6&v4), (v5&v4) or arithmetic carry chain of 32768/(257+2v) collapses w21!
# Wait: what is the EXACT minimal-degree ANF of w21(v0..v6, w20)? Let's print its degree-5 and degree-4 monomials!
cols = []
monoms = []
for deg in range(6):
    for comb in itertools.combinations(range(8), deg):
        m = sum(1 << j for j in comb)
        c = 0
        for r, z in enumerate(pts):
            if (int(z) & m) == m:
                c |= 1 << r
        cols.append(c)
        monoms.append(comb)
sol5 = solve(cols, yt)
assert sol5 is not None
used = [monoms[i] for i in range(len(monoms)) if (sol5 >> i) & 1]
by_deg = {}
for comb in used:
    by_deg.setdefault(len(comb), []).append(comb)
for deg in sorted(by_deg):
    print(f"  deg {deg}: {len(by_deg[deg])} terms, sample={by_deg[deg][:8]}")

print("\n=== 3. Test adding structured MSBs (v6&v5, v6&v4, v5&v4, etc.) + search for 3- or 4-hidden AND circuits ===")
# Notice: with 4 quadrant indicators (1 AND: q11 = v6&v5), how much does w21 simplify?
q11 = xs[6] & xs[5]
q10 = xs[6] & (ones ^ xs[5])
q01 = (ones ^ xs[6]) & xs[5]
q00 = (ones ^ xs[6]) & (ones ^ xs[5])
print("Check if w21 is quadratic in (xs + [q11]):", gf2_quad_check(ones, xs + [q11], yt)[0])
# Check with (q11, q00&v4, q01&v4, ...):
# Wait! Every octant is AT MOST deg 3, and 5 of 8 octants are deg 2!
# Wait: if we compute the 3 indicator bits for the 3 deg-3 octants (000, 001, 110) — wait:
# 000 = q00 & ~v4, 001 = q00 & v4, 110 = q11 & ~v4!
# ALL THREE are affine in just {q11, q00 & v4, q11 & v4} -> ONLY 3 HIDDEN ANDs!!
g0 = q11                    # v6 & v5
g1 = q00 & xs[4]            # (~v6 & ~v5) & v4
g2 = q11 & xs[4]            # (v6 & v5) & v4
print("Check quad in (xs + [g0, g1, g2]):", gf2_quad_check(ones, xs + [g0, g1, g2], yt)[0])
g3 = q01 & xs[4]
print("Check quad in (xs + [g0, g1, g2, g3]):", gf2_quad_check(ones, xs + [g0, g1, g2, g3], yt)[0])
g4 = q10 & xs[4]
print("Check quad in (xs + [g0..g4]):", gf2_quad_check(ones, xs + [g0, g1, g2, g3, g4], yt)[0])
