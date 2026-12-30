# SPDX-License-Identifier: Apache-2.0
"""Test seeded global synthesis + optimal 2-half / 4-quadrant / 8-octant / arithmetic constructions of w21.
Also test if ANY linear/quadratic split of w21 gives <= 10.5 T total!"""
import sys, itertools, time, random, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.find_w21_circuit import get_w21_data, bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, search_func

pts, y = get_w21_data()
ones, xs, yt = bitvecs(pts, y, 8)
# xs[0..6] = v0..v6, xs[7] = w20

# Check seeded octant ANDs!
g_000 = xs[2] & xs[3]
g_001 = (xs[0] ^ xs[1]) & (xs[0] ^ xs[3])
g_110 = (xs[1] ^ xs[2]) & (xs[1] ^ xs[4])
g_01  = xs[3] & xs[4]
g_q11 = xs[6] & xs[5]
g_s00 = (ones ^ xs[6]) & (ones ^ xs[5])

print("=== 1. Check degree & quad-solvability of w21 with octant ANDs + quadrant selectors ===")
for label, extra in [
    ("q11 + g000 + g001 + g110", [g_q11, g_000, g_001, g_110]),
    ("q11 + g000 + g001 + g110 + g01", [g_q11, g_000, g_001, g_110, g_01]),
    ("q11 + g000 + g001 + g110 + s00&v4", [g_q11, g_000, g_001, g_110, g_s00 & xs[4]]),
    ("q11 + s00&v4 + g000 + g001 + g110 + g01", [g_q11, g_s00 & xs[4], g_000, g_001, g_110, g_01]),
    ("all 5 octant selectors + g000,g001,g110", [g_q11, g_s00 & xs[4], (xs[5]^g_q11)&xs[4], (xs[6]^g_q11)&xs[4], g_q11&xs[4], g_000, g_001, g_110]),
]:
    res = quad_solve_min_rank(ones, xs + extra, yt, max_enum=9)
    print(f"  {label:45s}: {'SOLVABLE rk=' + str(res[0]) + ' (tot=' + str(len(extra)+res[0]) + ' T)' if res else 'NO'}")

# Wait! In the last one, EVERY octant is quadratic, so octant_sel * (linear in xs, g) is quadratic!
# Wait: why was "all 5 octant selectors + g000,g001,g110" NO or YES? Let's see!
# Because octant_sel * (A * B) is DEGREE 3 (cubic!), NOT quadratic!
# To make octant_sel * (A * B) quadratic, you need (octant_sel & A) OR (A & B) as a wire!

print("\n=== 2. Check DIRECT product-per-quadrant / per-octant exact minimal circuit! ===")
# Wait: if we put g_i = A_i & B_i (the ACTUAL rank-1 quadratic product of each octant!) as wires:
# For EVERY octant o in 0..7, O_o = L_o ^ (A_o & B_o) (or with 1 hidden AND h_o, O_o = L_o ^ (A_o(h_o) & B_o(h_o)))!
# Look at our 4 quadrants:
#   Q10 (1 T): L10 ^ P10   where P10 = (v1^w20)&(v3^w20)
#   Q01 (2 T after Q10): L01 ^ P01  where h01=v3&v4, P01 = A01(h01) & B01(h01)
#   Q11 (2 T raw): L11 ^ P11  where h11=(v1^v2)&(v1^v4), P11 = w20 & (v4 ^ h11)
#   O000 (2 T raw): L000 ^ P000
#   O001 (2 T raw): L001 ^ P001
# WAIT A SECOND!!
# Look at w21 = L_global ^ sum_q (s_q & (L_q ^ P_q))!!
# Suppose we compute ONLY ONE wire per piece, OR check if s_q & L_q is ALREADY quadratic in (xs + [q11])!!
# YES!! s_q is LINEAR in (1, v6, v5, q11)!! So s_q & L_q is ALREADY QUADRATIC in (xs + [q11])!!
# Let's check what rank (sum_q s_q & L_q) has!

# Check exact cost of EVERY piece with best possible base!
# Test subtracting EACH of the 5 polynomials (Q10, Q11, Q01, O000, O001) or linear functions!
# First check if Q11 ^ Q10_poly has a 2-T circuit if we allow 2-T with ANY h0 (exhaustive over all 6-var pairs? 64*63/2 = 2016 pairs -> 0.5 seconds!!).
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}
def q10_val(vi, a):
    v1, v2, v3, v4 = (vi>>1)&1, (vi>>2)&1, (vi>>3)&1, (vi>>4)&1
    return v2 ^ v3 ^ v4 ^ (v1 & v3) ^ (v1 & a) ^ (v3 & a)

print("\n=== 3. EXHAUSTIVE 1-hidden-AND check on Q11^Q10 and Q01^Q10 (all 2016 pairs!) ===")
for label, q in [("Q01^Q10", 1), ("Q11^Q10", 3), ("Q11 raw", 3), ("Q01 raw", 1)]:
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) == q:
            spts.append((vi & 31) | (a << 5))
            sy.append(val ^ (q10_val(vi, a) if "^Q10" in label else 0))
    o6, x6, yt6 = bitvecs(np.array(spts), np.array(sy), 6)
    # Precompute base basis
    base = {}
    def ins(b, w):
        while w:
            p = w.bit_length() - 1
            if p not in b: b[p] = w; return
            w ^= b[p]
    ins(base, o6)
    for w in x6: ins(base, w)
    for i in range(6):
        for j in range(i + 1, 6): ins(base, x6[i] & x6[j])
    bz = yt6
    for p in sorted(base.keys(), reverse=True):
        if (bz >> p) & 1: bz ^= base[p]
    # All 127 affine forms (actually 63 non-zero linear + 2 const = 126)
    affs = [(m, eval_aff(o6, x6, m)) for m in range(2, 128)]
    best = (99, None)
    seen = set()
    for i in range(len(affs)):
        ma, va = affs[i]
        for j in range(i + 1, len(affs)):
            mb, vb = affs[j]
            if (ma & ~1) == (mb & ~1): continue
            g = va & vb
            if not g or g == o6 or g in seen: continue
            seen.add(g)
            extra = {}
            for col in [g] + [g & w for w in x6]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in base: w ^= base[p]
                    elif p in extra: w ^= extra[p]
                    else: extra[p] = w; break
            z = bz
            while z:
                p = z.bit_length() - 1
                if p in base: z ^= base[p]
                elif p in extra: z ^= extra[p]
                else: break
            if z == 0:
                res = quad_solve_min_rank(o6, x6 + [g], yt6, 10)
                if 1 + res[0] < best[0]:
                    best = (1 + res[0], (ma, mb, res[0]))
                    if best[0] <= 2: break
        if best[0] <= 2: break
    print(f"  {label:10s}: exhaustive best 1-hidden = {best}")

print("\n=== 4. Test if Q00 (57 pts) or Q00^Q10 has a 4-T circuit (depth=2 rk=2 OR depth=3 rk=1) ===")
q00_p, q00_y = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) == 0:
        q00_p.append((vi & 31) | (a << 5)); q00_y.append(val)
q00_p, q00_y = np.array(q00_p), np.array(q00_y)
q00d_y = np.array([val ^ q10_val(int(p)&31, (int(p)>>5)&1) for p, val in zip(q00_p, q00_y)])
# Test depth=3 targeting 4 T on Q00^Q10 and Q00!
for label, yy in [("Q00_raw", q00_y), ("Q00^Q10", q00d_y)]:
    r = search_func(label, q00_p, yy, 6, n_hidden=3, budget_s=4.0, beam_w=10, seed=77, want_tot=4)
    print(f"  {label}: best = {r[:3] if r else None}")
