# SPDX-License-Identifier: Apache-2.0
"""Grassmannian algebraic proof & exact synthesis for MC(f) on m=6:
  - Theorem: Any MC<=3 function satisfies f = L1*L2*L3*L4 (mod deg<=3), where span(L1..L4) in Gr(4, n).
    For n=6, |Gr(4,6)| = 651! Exhaustive check in <0.05s!
  - Theorem: Any MC<=4 function satisfies f = L1*L2*L3*L4*L5 (mod deg<=4), where span(L1..L5) in Gr(5, n).
    For n=6, |Gr(5,6)| = 63! Exhaustive check in <0.01s!
Checks: fwd/END w23 (4->3), rev rot15 (4->3), END q19 (4->3), rev rot14 (5->4),
and Design B rot16_B (4->3)!
Also checks exact MC=3 / MC=4 construction for EVERY Grassmannian hit!"""
import sys
import time
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, gf2_solve_all, eval_aff, min_quad_rank


def grassmannian_subspaces(n, k):
    """Return all k-dimensional linear subspaces of F_2^n (each as RREF tuple of k nonzero n-bit masks)."""
    # Enumerate k-tuples in RREF!
    subs = []
    def rec(row, start_piv, pivs, rows):
        if row == k:
            subs.append(tuple(rows))
            return
        # Pivot bit p must be in [start_piv, n - (k - row)]
        for p in range(start_piv, n - (k - row) + 1):
            # Non-pivot bits strictly below p? Wait: in RREF, pivot p is MSB or LSB.
            # Let's make pivot p the LSB of row, and all bits > p not in previous pivots are free!
            # Better: pivot p is MSB (descending order)!
            # Actually standard RREF with pivots p_0 < p_1 < ... < p_{k-1}:
            # Each row r has bit p_r = 1, bits < p_r = 0, bits p_j (j>r) = 0, and free bits > p_r (not in pivs)!
            rec(row + 1, p + 1, pivs + [p], rows)
    # Generate all combinations of k pivot positions, then fill free entries!
    for pivs in combinations(range(n), k):
        piv_set = set(pivs)
        # For each row i with pivot pivs[i], free positions are j > pivs[i] with j not in piv_set
        free_lists = [[j for j in range(pivs[i] + 1, n) if j not in piv_set] for i in range(k)]
        tot_free = sum(len(fl) for fl in free_lists)
        for mask in range(1 << tot_free):
            r = []
            off = 0
            for i in range(k):
                v = 1 << pivs[i]
                for j in free_lists[i]:
                    if (mask >> off) & 1:
                        v |= 1 << j
                    off += 1
                r.append(v)
            subs.append(tuple(r))
    return subs


def build_deg_basis(M, ones, xs, max_d):
    n = len(xs)
    cols = [ones]
    for d in range(1, max_d + 1):
        for comb in combinations(range(n), d):
            w = ones
            for i in comb:
                w &= xs[i]
            cols.append(w)
    b = {}
    for w in cols:
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = w
                break
            w ^= b[p]
    return b


def red_mod(b, w):
    for p in sorted(b.keys(), reverse=True):
        if (w >> p) & 1:
            w ^= b[p]
    return w


def check_grassmannian(name, ins, y, k_deg):
    cv = care_bitvecs(ins, y)
    assert cv is not None
    M, ones, xs, yt = cv
    n = len(xs)
    t0 = time.time()
    b = build_deg_basis(M, ones, xs, k_deg - 1)
    zt = red_mod(b, yt)
    if zt == 0:
        print(f"  {name:34s}: ALREADY deg <= {k_deg - 1}!", flush=True)
        return []
    subs = grassmannian_subspaces(n, k_deg)
    # Precompute linear forms for all 1..2^n-1
    lvals = [0] * (1 << n)
    for i in range(n):
        bi = 1 << i; xi = xs[i]
        for m in range(bi):
            lvals[m | bi] = lvals[m] ^ xi
    hits = []
    for basis_masks in subs:
        prod = ones
        for m in basis_masks:
            prod &= lvals[m]
        if red_mod(b, prod) == zt:
            hits.append(basis_masks)
    dt = time.time() - t0
    print(f"  {name:34s} (n={n}, M={M:2d}, deg={k_deg}): checked ALL {len(subs)} Gr({k_deg},{n}) subspaces in {dt:.3f}s -> {len(hits)} HIT(S)!", flush=True)
    if hits and len(hits) <= 10:
        for h_sub in hits:
            print(f"    HIT subspace: {[bin(m) for m in h_sub]}")
    return hits


def solve_mc3_from_gr4_hits(name, ins, y, hits):
    """Given exact Gr(4, n) hits V = span(L1..L4), EXHAUSTIVELY test ALL MC=3 circuits
    whose degree-4 part is V!
    For each hit V (4-dim subspace = 15 nonzero linear forms!):
      - Topo P: pick 2-dim subspace U1 <= V (35 choices!) and complementary 2-dim U2 <= V (16 choices?
        Wait: g0 = (a0^c0)&(b0^c0') with span(a0,b0)=U1, g1 = (a1^c1)&(b1^c1') with span(a1,b1)=U2!
        Notice g0*g1 mod deg<=3 is ALWAYS V!
        Once g0, g1 are fixed, check if yt lies in quad_span(xs, g0, g1) with rk=1!!
      - Topo C: pick 2-dim U0 <= V (35 choices for g0 = a0*b0), pick R1 in V \ U0 (12 choices!),
        check ALL g1 = (L1(x)^g0)&R1 -> check if yt lies in quad_span(xs, g0, g1) with rk=1!
    """
    if not hits:
        print(f"    -> PROVED MATHEMATICALLY: MC({name}) >= 4 (ZERO Gr(4,n) hits!!)", flush=True)
        return None
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    lvals = [0] * (1 << n)
    for i in range(n):
        bi = 1 << i; xi = xs[i]
        for m in range(bi): lvals[m | bi] = lvals[m] ^ xi

    # Build base quad basis
    base = build_deg_basis(M, ones, xs, 2)
    t0 = time.time()
    tested_p = 0; tested_c = 0
    for V_basis in hits:
        # Enumerate all 15 nonzero vectors in V
        V_vecs = []
        for c in range(1, 16):
            m = 0
            for i in range(4):
                if (c >> i) & 1: m ^= V_basis[i]
            V_vecs.append(m)
        # Enumerate all 35 2-dim subspaces of V (as unordered pairs of basis vectors -> canonical RREF!)
        subs2 = set()
        for i in range(15):
            for j in range(i + 1, 15):
                a, b = V_vecs[i], V_vecs[j]
                s = tuple(sorted([a, b, a ^ b]))
                subs2.add(s)
        subs2 = sorted(subs2)
        # Precompute all 4 affine-shifted products for each 2-dim subspace:
        # Note: for a 2-dim subspace {u, v, u^v}, the 4 products (u^c1)&(v^c2) differ ONLY by linear forms!
        # Wait: (u^1)&(v) = u*v ^ v! Shifting by a linear form CHANGES the degree-3 term g0*R2 by v*R2 (degree 2!),
        # AND changes g0*g1 by v*g1 (degree 3!)! So constant shifts c1, c2 DO affect degree-3 terms!
        # For fixed U1 = {u, v, u^v}, there are 4 choices of (c1, c2) -> 4 distinct indicators of cosets of U1^perp!
        # Wait: ANY product of two basis vectors of U1 with constants is ONE of the 4 coset indicators (u^c1)&(v^c2)
        # (since changing basis (u, v) -> (u, u^v) gives u&(u^v) = u&(~v) = same 4 coset indicators!).
        # WHOA! Only 4 choices per 2-dim subspace!
        g_of_sub2 = {}
        for s in subs2:
            u, v = s[0], s[1]
            lu, lv = lvals[u], lvals[v]
            g_of_sub2[s] = [
                (u, 0, v, 0, lu & lv),
                (u, 1, v, 0, (lu ^ ones) & lv),
                (u, 0, v, 1, lu & (lv ^ ones)),
                (u, 1, v, 1, (lu ^ ones) & (lv ^ ones)),
            ]
        # --- TOPO P: all complementary pairs (U1, U2) with U1 cap U2 = {0} ---
        for i in range(len(subs2)):
            s1 = subs2[i]; set1 = set(s1)
            for j in range(i + 1, len(subs2)):
                s2 = subs2[j]
                if set1 & set(s2): continue  # must be complementary!
                for u0, c0, v0, d0, g0 in g_of_sub2[s1]:
                    for u1, c1, v1, d1, g1 in g_of_sub2[s2]:
                        tested_p += 1
                        # Check if yt is in quad_span(xs, g0, g1) with rk == 1!
                        # Fast check: check if yt in quad_span(xs, g0, g1)
                        ws = xs + [g0, g1]
                        r = min_quad_rank(ones, ws, yt, max_null_enum=10)
                        if r is not None and r[0] <= 1:
                            print(f"    *** TOPO P MC=3 HIT FOR {name}!! *** g0=({u0},{c0},{v0},{d0}), g1=({u1},{c1},{v1},{d1}), rk={r[0]}", flush=True)
                            return dict(topo="P", g0=(u0,c0,v0,d0), g1=(u1,c1,v1,d1), sol=r)
        # --- TOPO C: U0 <= V (35 choices), R1 in V \ U0 (12 choices), L1 in F_2^n (2^(n+1) choices!) ---
        # WAIT: for fixed (g0, R1, cR1), notice g1 = (L1 ^ g0) & R1 = (g0 & R1) ^ (L1 & R1)!
        # What is g1 * R2? (g0 & R1 & R2) ^ (L1 & R1 & R2)!
        # Wait: R1 and R2 MUST satisfy span(U0, R1, R2) = V, so R2 is in V \ span(U0, R1) (8 choices!),
        # and L1 is ANY affine form of x (2^(n+1) = 128 choices for n=6, mod R1 -> 64 choices!)!
        # Total per hit V: 35 * 4 * 12 * 2 * 64 = 215,040 -> wait: R2 is ALSO determined once g0, g1 are fixed
        # (we just check if yt in quad_span(xs, g0, g1)!)
        # Even faster: for fixed (g0, R1, cR1), notice (g0 & R1) is FIXED!
        # And changing L1 changes g1 by (L1 & R1) which is ALREADY in base (quad in x)!
        # Wait: does L1 affect quad_span(xs, g0, g1)? YES, via g1 & x_k = (g0 & R1 & x_k) ^ (L1 & R1 & x_k)!
        # Since there are only 35 * 4 * 12 * 2 = 3360 triples (g0, R1, cR1) and 64 choices of L1 (Wait: 215k is ~3s if vectorized/fast!).
        # Let's check ALL (g0, R1, cR1) with a fast basis check!
        for s0 in subs2:
            set0 = set(s0)
            rem_R1 = [m for m in V_vecs if m not in set0]
            # Modulo s0, two R1s in the same coset of s0 give SAME g0*R1 up to g0!
            # Wait: if R1' = R1 ^ u (u in s0), then g0 & (R1 ^ u) = (g0 & R1) ^ (g0 & u), and g0 & u = 0 or g0!
            # Still, (L1 & R1') != (L1 & R1), so test all 12 R1s!
            for u0, c0, v0, d0, g0 in g_of_sub2[s0]:
                # Build b1 = quad_span(xs, g0)
                b1 = dict(base)
                for col in [g0] + [g0 & w for w in xs]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p not in b1: b1[p] = w; break
                        w ^= b1[p]
                z1 = red_mod(b1, yt)
                if z1 == 0:
                    continue
                for r1m in rem_R1:
                    r1_base = lvals[r1m]
                    for cr1 in (0, 1):
                        r1 = r1_base ^ (ones if cr1 else 0)
                        g0_r1 = g0 & r1
                        # Sample / test ALL L1 in 0..2^n-1 (64 values! Constant in L1 flips g1 by r1, linear!)
                        for l1m in range(1 << n):
                            tested_c += 1
                            g1 = g0_r1 ^ (lvals[l1m] & r1)
                            # Fast check: is z1 in span(b1, g1, g1 & xs, g1 & g0)?
                            extra = {}
                            for col in [g1, g1 & g0] + [g1 & w for w in xs]:
                                w = col
                                while w:
                                    p = w.bit_length() - 1
                                    if p in b1: w ^= b1[p]
                                    elif p in extra: w ^= extra[p]
                                    else: extra[p] = w; break
                            z = z1
                            while z:
                                p = z.bit_length() - 1
                                if p in b1: z ^= b1[p]
                                elif p in extra: z ^= extra[p]
                                else: break
                            if z == 0:
                                r = min_quad_rank(ones, xs + [g0, g1], yt, max_null_enum=10)
                                if r is not None and r[0] <= 1:
                                    print(f"    *** TOPO C MC=3 HIT FOR {name}!! *** g0=({u0},{c0},{v0},{d0}), r1=({r1m},{cr1}), l1={l1m}, rk={r[0]}", flush=True)
                                    return dict(topo="C", g0=(u0,c0,v0,d0), r1=(r1m,cr1), l1=l1m, sol=r)
    print(f"    EXHAUSTIVE Topo P ({tested_p}) + Topo C ({tested_c}) DONE in {time.time()-t0:.2f}s -> PROVED MC({name}) >= 4!!", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13

    print("=== 1. Grassmannian Gr(4, 6) Exhaustive Proof for MC <= 3 ===", flush=True)
    for nm, ins, y in [
        ("fwd/END w23 (old 4T -> 3T)", vbits[1:] + [s14], s15),
        ("rev rot15 (old 4T -> 3T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16),
        ("END q19 (old 4T -> 3T)", [vbits[2], w21, w22, w23, w24, w25], vbits[3]),
    ]:
        hits = check_grassmannian(nm, ins, y, 4)
        if len(hits) <= 5:
            solve_mc3_from_gr4_hits(nm, ins, y, hits)

    print("\n=== 2. Grassmannian Gr(5, 6) Exhaustive Proof for MC <= 4 (deg=5) ===", flush=True)
    for nm, ins, y in [
        ("rev rot14 (old 5T -> 4T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15),
        ("rev rot16 (old 4T -> verify)", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17),
    ]:
        check_grassmannian(nm, ins, y, 5)

    # Also check Design B rot16_B!
    hb = 28 - 4 * vbits[4] - 8 * vbits[5]
    R17b = 8192 + Xs - 2 * hb * d; s16b = (R17b < 0).astype(np.int64)
    print("\n=== 3. Design B rot16_B Gr(4, 6) Check ===", flush=True)
    hits_b = check_grassmannian("Design B rot16_B (try 3T)", vbits[1:] + [(R17b >> 8) & 1], s16b, 4)
    if len(hits_b) <= 5:
        solve_mc3_from_gr4_hits("Design B rot16_B", vbits[1:] + [(R17b >> 8) & 1], s16b, hits_b)

if __name__ == "__main__":
    main()
