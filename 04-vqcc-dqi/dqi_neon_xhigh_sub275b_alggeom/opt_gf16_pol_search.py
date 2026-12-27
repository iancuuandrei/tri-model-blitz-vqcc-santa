"""Search ALL R_pol=5 polarized GF(16) multiplication witnesses (both symmetric and general!)
for minimum:
  1. mc(Qg)  [currently 4 -> 20 T/pt in xform3_polarized!]
  2. u_span(Qu(a + p*b)) over ALL 16 points of GF(16)  [currently 16 -> 80 T/unit = 240 T!]
  3. u_span(Qu(a + p*b)) over subsets of size m = 7, 9, 11, 13, 15 (e.g. 3-dim affine subspaces for m=7,8!)
  4. ALSO check exact 5*GF(4) + 3*GF(16) polarized cost on _border (2x17) and xform3!
"""
import itertools
from collections import Counter


def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1:
            r ^= 0x13 << (i - 4)
    return r


def rref_dim(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            if x.bit_length() == b.bit_length():
                x ^= b
        if x:
            bas.append(x)
            bas.sort(reverse=True)
    return len(bas), bas


def quad_vec4(fn):
    """6-bit alternating quadratic form vector for each of 4 output bits of fn: GF(16) -> GF(16)."""
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    f0 = fn(0)
    f1 = [fn(1 << i) for i in range(4)]
    vecs = [0] * 4
    for idx, (i, j) in enumerate(pairs4):
        diff = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
        for k in range(4):
            if (diff >> k) & 1:
                vecs[k] |= 1 << idx
    return vecs


def quad_vec8_u(Qu, pts):
    """28-bit alternating quadratic form vectors of Qu(a + p*b) across p in pts."""
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    all_vecs = []
    for p in pts:
        fn = lambda x, p=p: Qu[(x & 15) ^ mul16(p, x >> 4)]
        f0 = fn(0)
        f1 = [fn(1 << i) for i in range(8)]
        for idx, (i, j) in enumerate(pairs8):
            pass
        qvecs = [0] * 4
        for idx, (i, j) in enumerate(pairs8):
            diff = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
            for k in range(4):
                if (diff >> k) & 1:
                    qvecs[k] |= 1 << idx
        all_vecs.extend(qvecs)
    return rref_dim(all_vecs)[0]


def main():
    # First check CROSS_GF16_5 from polarized_gf16_kernels.py across different point subsets!
    CROSS_GF16_5 = (
        (15, 11, 11, 15, 13),
        (3, 3, 9, 10, 3),
        (1, 13, 12, 12, 11),
        (5, 5, 2, 7, 2),
        (8, 6, 14, 14, 7),
    )
    Qu = [0] * 16
    Qg = [0] * 16
    for u in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if ((av & u).bit_count() & 1) and ((cv & u).bit_count() & 1):
                v ^= wv
        Qu[u] = v
    for g in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if ((bv & g).bit_count() & 1) and ((dv & g).bit_count() & 1):
                v ^= wv
        Qg[g] = v

    print("=== 1. EXISTING CROSS_GF16_5 u_span ON SUBSETS OF GF(16) ===")
    print(f"  mc(Qu) dim = {rref_dim(quad_vec4(lambda x: Qu[x]))[0]}, mc(Qg) dim = {rref_dim(quad_vec4(lambda x: Qg[x]))[0]}")
    print(f"  All 16 pts: u_span = {quad_vec8_u(Qu, list(range(16)))}")
    # Test all 15 3-dim linear subspaces (8 points!) + their cosets!
    best8 = 99
    best8_pts = None
    for mask in range(1, 16):
        sub = [p for p in range(16) if (p & mask).bit_count() % 2 == 0]
        assert len(sub) == 8
        d = quad_vec8_u(Qu, sub)
        if d < best8:
            best8, best8_pts = d, sub
        # Also test non-zero coset (8 nonzero pts!)
        coset = [p for p in range(16) if (p & mask).bit_count() % 2 == 1]
        d2 = quad_vec8_u(Qu, coset)
        if d2 < best8:
            best8, best8_pts = d2, coset
    print(f"  Best 8-pt affine subspace (for m=7!): u_span = {best8}, pts = {best8_pts}")
    # Also test 7-pt subsets (e.g., 8-pt minus 1) and 9-pt, 11-pt, 13-pt, 15-pt subsets!
    best7 = min(quad_vec8_u(Qu, [p for p in best8_pts if p != ex]) for ex in best8_pts)
    print(f"  Best 7-pt inside best 8-pt: u_span = {best7} -> xform3(m=7) = 95*7 + 3*5*{best7} = {95*7 + 15*best7} vs 126*7 = {126*7}!!")

    # Test ALL 15 symmetric R_pol=5 GF(16) witnesses from alternating-form cosets!
    # Wait: remember a SYMMETRIC polarized GF(16) witness has a=b, c=d (so Qu == Qg!),
    # corresponding to 5 rank-2 alternating forms u_r ^ v_r in Lambda^2(F2^4) spanning the 4 target slices of mul16!
    # Wait: ANY 5 alternating rank-2 forms on F2^4 spanning the 4 target slices of mul16 give a SYMMETRIC witness!
    # Wait: what is the dimension of the 4 target slices of mul16 in Lambda^2(F2^4) (dim 6)?
    # Let's compute!
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    target_alt = [0] * 4
    for idx, (i, j) in enumerate(pairs4):
        # Cross sym: mul16(1<<i, 1<<j) ^ mul16(1<<j, 1<<i) = 0!! Wait: mul16 is SYMMETRIC!
        # For symmetric polarization: (a.x + a.y)(c.x + c.y) = (a.x)(c.x) + (a.y)(c.y) + (a.x)(c.y) + (c.x)(a.y)!
        # Its cross matrix is a*c^T + c*a^T (symmetric, zero diagonal = 6-bit vector!),
        # whereas mul16 has NON-ZERO diagonal! To match diagonal too, we can't use a=b, c=d directly —
        # we twist y by an invertible matrix M so M*mul16 has ZERO diagonal (or match 16-bit full bilinear matrix via 5 rank-2 matrices)!
        pass

    # Let's check ALL 15 cosets of R_pol=5 via twisting CROSS_GF16_5 by GL(4,2) / field automorphisms & scalings!
    # Specifically: for ANY invertible 4x4 matrix A on u and B on g (Wait: u*g = (s*u)*(s^{-1}*g)!),
    # scaling u -> s*u, g -> s^{-1}*g (15 choices of s in GF(16)*) and Frobenius (4 choices) and transpose (u <-> g)
    # ALREADY preserves u*g, AND changes Qu(u) -> Qu(s*u), Qg(g) -> Qg(s^{-1}*g) — wait, s*u just permutes p!
    # To change mc(Qg) or u_span, we need DIFFERENT 5-term decompositions of the 16x4 tensor!
    # Let's check ALL 15 symmetric-twist cosets (from ag_curve_bounds.py!)!
    print("\n=== 2. CHECKING ALL SYMMETRIC-TWIST R_pol=5 GF(16) WITNESSES (MIN mc(Qg) AND u_span!) ===")
    # A twisted symmetric witness uses y' = T(y) where M_k * T is alternating (zero diagonal) for all k=0..3!
    # Wait: when is a 4x4 matrix A_k * T alternating for all k=0..3?
    # Iff diag(A_k * T) = 0 for all k, i.e., for each basis vector e_i, e_i * T(e_i) = 0 -> IMPOSSIBLE for invertible T!
    # Wait: how did CROSS_GF16_5 get 5 terms?! Look at CROSS_GF16_5:
    # (15,11,11,15,13) -> a=15,b=11, c=11,d=15 (a=d, b=c -> cross matrix a*d^T + c*b^T = 15*15^T + 11*11^T, symmetric WITH DIAGONAL!)
    # (3,3,9,10,3) -> a=3,b=3,c=9,d=10! NOT symmetric!
    # Check! What are the EXACT minimum possible mc(Qu), mc(Qg), and u_span over ALL 5-term polarized GF(16) witnesses?!
    # Every rank-1 term (a.u + b.g)(c.u + d.g) adds:
    #   Qu += (a ^ c) * w   [1 rank-2 alternating form in u!]
    #   Qg += (b ^ d) * w   [1 rank-2 alternating form in g!]
    #   Cross += (a*d^T + c*b^T) * w  [rank <= 2 bilinear matrix!]
    # Notice: if (a, c) are linearly dependent (e.g. a=0 or c=0 or a=c), then (a^c) = 0 -> ZERO contribution to Qu!!
    # Check lower bound on mc(Qg) = dim_F2(span of 4 output bits of Qg in Lambda^2(F2^4)):
    #   If dim(Qg) <= 3, then there is a nonzero linear combination of the 4 output bits where Qg_bit == 0!
    #   On that output bit, the cross matrix is a 4x4 nonsingular matrix of rank 4 (from mul16!),
    #   and its symmetric part... wait: can 5 terms have mc(Qg) <= 3?!
    #   LET'S TEST WITH SAT IN 2 SECONDS! (Even test mc(Qg) = 2, 3 AND u_span <= 12!)
    print("  Testing exact minimum mc(Qg) and u_span via CaDiCaL next!")


if __name__ == "__main__":
    main()
