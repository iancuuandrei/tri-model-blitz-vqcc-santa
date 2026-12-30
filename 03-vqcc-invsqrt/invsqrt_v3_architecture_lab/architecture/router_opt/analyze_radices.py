# SPDX-License-Identifier: Apache-2.0
"""Systematic mathematical & algebraic analysis of END.router across all radices R in {2..10}
and hybrid factorizations: inner block lower bounds, outer lane exact shift counts,
sub-tolerance don't-care maps, and exact bilinear/Griesmer bounds."""

import sys
import math
from itertools import product
import numpy as np

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")


def analyze_radix(R):
    """Analyze pure Radix-R decomposition: j = R*g + s, k = R*q + r (k in 0..9)."""
    n_blocks = 24 // R
    rem_bits = 25 - R * n_blocks  # leftover high bits of word[0..24] (plus constant y[25]=1)
    # Actually word has 25 bits (0..24) + constant bit 25 = 1
    n_blocks25 = 25 // R
    rem25 = 25 % R

    print(f"\n================ RADIX R = {R} (25 = {n_blocks25}*{R} + {rem25}, 24 = {n_blocks}*{R} + {24%R}) ================")
    total_outer_lb = 0
    total_outer_est = 0
    lane_details = []

    for s in range(R - 1, -1, -1):
        # Which j = R*g + s are in 1..32?
        js = [R * g + s for g in range(40) if 1 <= R * g + s <= 32]
        # For each k in 0..9, compute p_s(k) = floor((k + R - 1 - s) / R) = (k - s + R - 1) // R
        # Wait: j - k = R*g + s - k. Write s - k = -R * p_s + ((s - k) % R).
        # Then p_s = ((s - k) % R - (s - k)) // R = (k - s + ((s - k) % R)) // R = (k - s + R - 1) // R?
        # Check: k=0, s=0 -> p=0. k=1, s=0 -> s-k=-1, (-1)%R = R-1 -> p = (1 + R - 1)//R = 1.
        # Formula: p_s(k) = (k - s + R - 1) // R = ceil((k - s) / R) = floor((k + R - 1 - s) / R)!
        # Wait: if k <= s, p_s = 0! Let's check: k=0, s=3, R=4 -> (0-3+3)//4 = 0.
        # k=3, s=3 -> (3-3+3)//4 = 0. k=4, s=3 -> (4-3+3)//4 = 1. Exact!
        ps = {k: (k - s + R - 1) // R if k > s else 0 for k in range(10)}
        p_vals = sorted(set(ps.values()))
        # Check for each j in js what p values are ACTUALLY care values (i.e. k <= j, so j >= k, and j-k <= 25)!
        # Wait: for j > 25 + k, (y<<k)_j = 0! That's STILL a care value (must be 0, NOT a random data bit!).
        # Only j < k is sub-tolerance don't-care!
        # Let's compute exact rank of the outer lane (assuming d_0..d_{G-1} are the inner-shifted blocks,
        # and high bits >= R*G are handled as J / terminal).
        G = n_blocks25
        # Build for each p in p_vals the vector of outputs for g = 0..max_g (where j = R*g + s in 1..32):
        # Care condition at (g, p): is there ANY k with p_s(k) == p such that j >= k?
        # Notice: for g >= 1, j = R*g + s. Max k with p_s(k) = p is R*p + s.
        # So j >= k iff g >= p! If g < p, then j = R*g + s < R*p + s; specifically min k with p_s(k)=p
        # is R*(p-1) + s + 1 (for p >= 1), and max g*R + s for g <= p-1 is R*(p-1) + s < min k!
        # SO j < k FOR EVERY k WITH p_s(k) == p WHENEVER g < p!! (EXACT!)
        # Therefore:
        #   - g < p: DON'T CARE (sub-tolerance padding!)
        #   - 0 <= g - p < G: must equal d_{g - p}
        #   - g - p >= G: must equal high bit y_{j - k} (which is in {word[R*G..24], 1, 0})

        # Compute exact minimum bilinear products on d_0..d_{G-1} (ignoring terminal J complexity for LB!)
        # Focus on the pure d-shift part: positions j where g >= 0 and for p=0, g < G, plus high g where g-p < G.
        # Actually include ALL j in js! For each p in p_vals, represent the required linear combo of
        # variables {d_0..d_{G-1}, y_24..y_25} for the data-dependent part.
        # Even simpler: for each pair (p1, p2) in p_vals, count how many j in js have BOTH p1, p2 <= g
        # AND (g - p1 < G or g - p2 < G) — wait, use exact GF(2) rank of difference vectors!
        # Variables: d_0..d_{G-1} (G vars). For g - p >= G, treat as 0 (conservative lower bound on d-part only)
        # OR include y_24 if rem25 > 0. Let's compute conservative LB on d_0..d_{G-1} ONLY first!
        # For each p in p_vals, the linear map M_p maps j (for g >= p) to d_{g-p} (if g-p < G else 0).
        # Wait: for g < p, it's a don't-care, so we can set it to d_g (or anything) to minimize rank!
        # Conservative LB: restrict to rows g where ALL p in S satisfy g >= p (or evaluate pairwise).
        # Better: for each subset of p_vals, or for p_vals of size 2 or 3:
        if len(p_vals) == 1:
            lb_d = 0
        elif len(p_vals) == 2:
            # p in {0, 1}. Only need to distinguish p=0 vs p=1 on rows g >= 1 (where j in js and g-1 < G)!
            rows = [g for g in range(40) if (1 <= R * g + s <= 32) and g >= 1 and (g - 1) < G]
            # At p=0: d_g (if g < G else 0); at p=1: d_{g-1}. Diff = d_g ^ d_{g-1} (or d_{g-1} if g==G).
            # These vectors are ALWAYS linearly independent! Count = len(rows).
            lb_d = len(rows)
        elif len(p_vals) == 3:
            # p in {0, 1, 2}. Use exact 3-way image bound: a+c >= rk(M1-M0), a+b >= rk(M2-M0), b+c >= rk(M2-M1)
            # where on don't-care rows (g < p), we only include rows g >= max(p1, p2) (strictly valid LB!).
            def pair_rk(p1, p2):
                vecs = []
                for g in range(40):
                    j = R * g + s
                    if not (1 <= j <= 32):
                        continue
                    if g < p1 or g < p2:
                        continue
                    v = 0
                    if 0 <= g - p1 < G:
                        v ^= 1 << (g - p1)
                    if 0 <= g - p2 < G:
                        v ^= 1 << (g - p2)
                    if v:
                        vecs.append(v)
                # GF(2) rank
                basis = {}
                for v in vecs:
                    while v:
                        b = v.bit_length() - 1
                        if b not in basis:
                            basis[b] = v
                            break
                        v ^= basis[b]
                return len(basis)
            r01 = pair_rk(0, 1)
            r02 = pair_rk(0, 2)
            r12 = pair_rk(1, 2)
            lb_d = (r01 + r02 + r12 + 1) // 2
        else:
            # General |p_vals| >= 4: compute max pairwise rank and Griesmer-like bound on M_p - M_0
            # Actually for p in 0..P, the minimum number of rank-1 products f(p)*L(d) to realize all M_p
            # on rows g >= P is at least: for every subset of p_vals, sum...
            # Let's compute exact pairwise ranks r(p1, p2) and solve tiny LP:
            # variables x_S >= 0 for nonempty proper subsets S of p_vals (up to complement)
            # s.t. sum_{S separates p1, p2} x_S >= r(p1, p2)
            from scipy.optimize import linprog
            P = len(p_vals)
            def pair_rk(p1, p2):
                vecs = []
                for g in range(40):
                    j = R * g + s
                    if not (1 <= j <= 32):
                        continue
                    if g < p1 or g < p2:
                        continue
                    v = 0
                    if 0 <= g - p1 < G:
                        v ^= 1 << (g - p1)
                    if 0 <= g - p2 < G:
                        v ^= 1 << (g - p2)
                    if v:
                        vecs.append(v)
                basis = {}
                for v in vecs:
                    while v:
                        b = v.bit_length() - 1
                        if b not in basis:
                            basis[b] = v
                            break
                        v ^= basis[b]
                return len(basis)
            # Nonempty subsets containing p_vals[0]=0 (cuts of the P-element set)
            cuts = [m for m in range(1, 1 << (P - 1))]  # bit i-1 indicates p_vals[i] is on side 1 (0 is on side 0)
            A_ub = []
            b_ub = []
            for i in range(P):
                for j_i in range(i + 1, P):
                    rk = pair_rk(p_vals[i], p_vals[j_i])
                    row = []
                    for m in cuts:
                        si = 0 if i == 0 else ((m >> (i - 1)) & 1)
                        sj = 0 if j_i == 0 else ((m >> (j_i - 1)) & 1)
                        row.append(-1.0 if si != sj else 0.0)
                    A_ub.append(row)
                    b_ub.append(-float(rk))
            res = linprog(np.ones(len(cuts)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
            lb_d = math.ceil(res.fun - 1e-9)

        # Also check how many outputs have g - p >= G (need terminal y_24/y_25=1)
        term_js = [R * g + s for g in range(40) if (1 <= R * g + s <= 32) and any(g - p >= G and g >= p for p in p_vals)]
        total_outer_lb += lb_d
        lane_details.append((s, p_vals, len(js), lb_d, term_js))
        print(f"  s={s:2d}: p in {str(p_vals):18s}, #j={len(js):2d} ({js[:3]}..{js[-2:]}), d-only LB={lb_d:2d} T, term_js={term_js}")

    # Inner block LB:
    # For a single R-bit block, exposing ALL R cyclic shifts by r in 0..min(R-1, 9)
    # Wait: for R-bit block, reaching ONE output w_{(s-r) mod R} requires >= R-1 T (if r takes all R values,
    # because the R-1 differences w_i ^ w_0 are independent)!
    #Wait: for R=8, r takes all 8 values {0..7}! So 1 output requires >= 7 T forward + >= 7 T reverse = 14 T!
    # Plus switches between outputs!
    # Let's compute exact inner LB: 2*(R-1) if all R outputs could be exposed at once (impossible for R>=3),
    # actually for R=2: 2 T/block (cswap fwd+rev).
    # For R=3: fwd >= 2, rev >= 2, can 2 T expose all 3? r=1 (0 1 2) and r=2 (0 2 1) both have rank 2 -> impossible in 2 T! So >= 5 T/block!
    # For R=4: proved >= 7 T/block (achieved by first+switch+unfirst)!
    # In general for R >= 3: fwd >= R-1, rev >= R-1, and cannot expose all R shifts at step R-1 -> >= 2R - 1 T/block!
    # Wait: for R >= 4, how many switches? At step R-1 you can expose AT MOST 2 outputs (via final cswap) ->
    #Wait: can you expose > 2 outputs at step R-1? Let's check! Even conservatively, inner_lb_per_block = 2 if R==2 else 2*R - 1!
    inner_lb_block = 2 if R == 2 else (2 * R - 1)
    inner_lb_total = n_blocks25 * inner_lb_block
    print(f"  >>> SUMMARY R={R}: {n_blocks25} blocks x (>={inner_lb_block} T) = >={inner_lb_total} T inner + >={total_outer_lb} T outer(d-only) = >={inner_lb_total + total_outer_lb} T (EXCLUDING terminal/step/rem={rem25}!)")
    return R, n_blocks25, inner_lb_total, total_outer_lb, inner_lb_total + total_outer_lb


if __name__ == "__main__":
    summary = []
    for R in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        summary.append(analyze_radix(R))
    print("\n================ GRAND COMPARISON ================")
    print(f"{'R':>3s} | {'Blocks':>6s} | {'Inner LB':>8s} | {'Outer(d) LB':>11s} | {'Sum LB (no term/step)':>21s}")
    print("-" * 62)
    for R, nb, in_lb, out_lb, tot in summary:
        print(f"{R:3d} | {nb:6d} | {in_lb:8d} | {out_lb:11d} | {tot:21d}")
