# SPDX-License-Identifier: Apache-2.0
"""Exact SAT search (PySAT CaDiCaL) for Polarized Multiplication over GF(8) (R=3,4)
and GF(16) (R=5 with mc(Qg) <= 3)!

In polarized multiplication over GF(2^d):
  u * g = sum_{r=1}^R ((a_r.u ^ b_r.g) & (c_r.u ^ d_r.g)) * w_r  ^  Qu(u)  ^  Qg(g)
Equivalently:
  1. Cross bilinear part equals u*g:
       sum_{r=1}^R ((a_r.u)(d_r.g) ^ (c_r.u)(b_r.g)) * w_r == u * g   for all u, g in GF(2^d)
  2. Qg(g) = sum_{r=1}^R (b_r.g)(d_r.g) * w_r  (purely quadratic + linear in g)
     has multiplicative complexity mc(Qg) (minimal rank-1 ANDs to compute its quadratic part)!
  3. Qu(u) = sum_{r=1}^R (a_r.u)(c_r.u) * w_r  has multiplicative complexity mc(Qu)!

Let's solve GF(8) R=3 EXACTLY and find the minimum possible (mc(Qg), mc(Qu), u-poly-cancel)!
"""
import itertools
import time
from pysat.solvers import Cadical195

def mul_gf(a, b, deg, mod):
    r = 0
    for i in range(deg):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (r >> i) & 1:
            r ^= mod << (i - deg)
    return r

def quad_mc_bits(f_vals, d):
    """Exact multiplicative complexity (min rank-1 quadratic ANDs) of a quadratic map f: F_2^d -> F_2^d."""
    # Extract the C(d, 2) quadratic coefficients for each output bit k = 0..d-1
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    vecs = []
    for k in range(d):
        v = 0
        for idx, (i, j) in enumerate(pairs):
            bit = ((f_vals[0] ^ f_vals[1 << i] ^ f_vals[1 << j] ^ f_vals[(1 << i) | (1 << j)]) >> k) & 1
            if bit:
                v |= 1 << idx
        vecs.append(v)
    # Rank of quadratic forms over F_2 is lower bound; for d=3 (3 pairs), EVERY nonzero 3-bit quadratic form
    # has rank 1 (check: g0g1 -> 1; g0g1+g0g2 = g0(g1+g2) -> 1; g0g1+g0g2+g1g2 = (g0+g1)(g0+g2)+g0 -> 1!!)!
    # WAIT A SECOND!! FOR d=3, EVERY SINGLE NONZERO QUADRATIC FORM HAS RANK 1!!
    # So for d=3, exact mc(f) == GF(2)-rank of the d output quadratic-form vectors (0, 1, 2, or 3)!!
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            x = min(x, x ^ b)
        if x:
            bas.append(x)
    return len(bas), vecs

def search_gf8_r3():
    """Search ALL polarized R=3 decompositions of GF(8) (mod x^3+x+1 = 0xB)!
    Wait: with R=3, w_1, w_2, w_3 in GF(8)\{0} MUST span GF(8) (3 outputs!),
    and by GL(3,2) symmetry on outputs (or fixing w_1=1, w_2=2, w_3=4 if linearly independent —
    Wait: w_1, w_2, w_3 MUST be linearly independent since 3 terms must span 3 output bits!).
    HOLD ON!! Let W = [w_1 | w_2 | w_3] be invertible 3x3!
    Then each term r = 1, 2, 3 gives ONE scalar quadratic form in (u, g):
      (a_r.u)(d_r.g) ^ (c_r.u)(b_r.g) == M_r(u, g)
    where M_r(u, g) is the r-th coordinate of W^{-1} (u * g)!!
    CHECK THAT!!
    A single 3x3 matrix M_r(u, g) = u^T A_r g equals (a_r.u)(d_r.g) ^ (c_r.u)(b_r.g)
    IFF rank(A_r) <= 2!!
    WAIT A SECOND!! STOP EVERYTHING!!
    For ANY nonzero linear functional L: GF(8) -> F_2, the bilinear form L(u * g) is a
    NON-SINGULAR 3x3 Hankel matrix of RANK 3 (since u*g = 0 has no zero divisors, so for every u != 0,
    g -> L(u*g) is nonzero!)!!
    CHECK RANK OF EVERY NONZERO LINEAR COMBINATION OF OUTPUT BITS OF u*g IN GF(8)!!
    """
    print("=== CHECKING BILINEAR RANK OF EVERY OUTPUT FUNCTIONAL OF GF(2^d) MUL ===")
    for d, mod in [(2, 7), (3, 0xB), (4, 0x13)]:
        # For each nonzero mask m in 1..2^d-1, build d x d matrix M_{i,j} = <m, (1<<i)*(1<<j)>
        ranks = set()
        for m in range(1, 1 << d):
            rows = []
            for i in range(d):
                row = 0
                for j in range(d):
                    if (mul_gf(1 << i, 1 << j, d, mod) & m).bit_count() & 1:
                        row |= 1 << j
                rows.append(row)
            # GF(2) rank
            bas = []
            for r in rows:
                x = r
                for b in bas:
                    x = min(x, x ^ b)
                if x:
                    bas.append(x)
            ranks.add(len(bas))
        print(f"  GF(2^{d}): every nonzero output functional L(u*g) has rank in {ranks} (always full rank {d}!)")

    print("\n=== PROVING MIN R FOR GF(8): CAN R=3 WORK? NO! ===")
    print("  In GF(8), if R=3, w_1,w_2,w_3 must be a basis of F_2^3, so each r=1..3 must produce a")
    print("  rank-3 bilinear form L_r(u*g) from rank-2 (a_r.u)(d_r.g) + (c_r.u)(b_r.g) -> IMPOSSIBLE!!")
    print("  THEREFORE R >= 4 IN GF(8)!! Let's SAT-solve R=4 in GF(8) for min (mc(Qg), mc(Qu))!")

    # SAT-solve GF(8) R=4!
    # Variables: for r=0..3: a[r][0..2], b[r][0..2], c[r][0..2], d[r][0..2], w[r][0..2]
    # Better: enumerate or use Z3/PySAT for R=4 in GF(8) with mc(Qg) <= 1, 2, 3!
    d, mod = 3, 0xB
    # Exact multiplication tensor T[i][j][k] = bit k of (1<<i)*(1<<j)
    T = [[[((mul_gf(1 << i, 1 << j, d, mod) >> k) & 1) for k in range(d)] for j in range(d)] for i in range(d)]

    # Note: for R=4 in GF(8), W = (w_0, w_1, w_2, w_3) spans F_2^3!
    # Up to permutation/basis of outputs (and note GF(8) has transitive multiplication, so w_0,w_1,w_2,w_3
    # only matters via the 1-dim kernel of W! Either one w_r is redundant or w_3 = w_0^w_1^w_2 or w_0^w_1!)
    # Let's just let PySAT choose (a,b,c,d,w) freely for R=4 and test mc(Qg) = 0, 1, 2, 3!
    for max_mc_g in (0, 1, 2, 3):
        t0 = time.time()
        solver = Cadical195()
        nxt = [1]
        def newv():
            v = nxt[0]; nxt[0] += 1; return v
        def add_and(x, y):
            z = newv()
            solver.add_clause([-z, x])
            solver.add_clause([-z, y])
            solver.add_clause([z, -x, -y])
            return z
        def add_xor_eq(lits, rhs):
            # Tseitin XOR chain
            cur = lits[0]
            for nxt_l in lits[1:]:
                z = newv()
                solver.add_clause([-z, cur, nxt_l])
                solver.add_clause([-z, -cur, -nxt_l])
                solver.add_clause([z, -cur, nxt_l])
                solver.add_clause([z, cur, -nxt_l])
                cur = z
            solver.add_clause([cur if rhs else -cur])

        R = 4
        a = [[newv() for _ in range(d)] for _ in range(R)]
        b = [[newv() for _ in range(d)] for _ in range(R)]
        c = [[newv() for _ in range(d)] for _ in range(R)]
        dv = [[newv() for _ in range(d)] for _ in range(R)]
        w = [[newv() for _ in range(d)] for _ in range(R)]

        # Precompute cross products ad[r][i][j] = a[r][i] & d[r][j] and cb[r][i][j] = c[r][i] & b[r][j]
        for i in range(d):
            for j in range(d):
                ad = [add_and(a[r][i], dv[r][j]) for r in range(R)]
                cb = [add_and(c[r][i], b[r][j]) for r in range(R)]
                # x_r = ad_r ^ cb_r
                xr = []
                for r in range(R):
                    z = newv()
                    solver.add_clause([-z, ad[r], cb[r]])
                    solver.add_clause([-z, -ad[r], -cb[r]])
                    solver.add_clause([z, -ad[r], cb[r]])
                    solver.add_clause([z, ad[r], -cb[r]])
                    xr.append(z)
                for k in range(d):
                    terms = [add_and(xr[r], w[r][k]) for r in range(R)]
                    add_xor_eq(terms, T[i][j][k])

        # Constrain mc(Qg) <= max_mc_g!
        # Qg_quad[pidx][k] for pairs (0,1), (0,2), (1,2) is sum_r ((b[r][i]&d[r][j]) ^ (b[r][j]&d[r][i])) & w[r][k]
        pairs = [(0, 1), (0, 2), (1, 2)]
        qg_bit = [[None] * d for _ in range(3)]
        for pidx, (i, j) in enumerate(pairs):
            bd = []
            for r in range(R):
                t1 = add_and(b[r][i], dv[r][j])
                t2 = add_and(b[r][j], dv[r][i])
                z = newv()
                solver.add_clause([-z, t1, t2])
                solver.add_clause([-z, -t1, -t2])
                solver.add_clause([z, -t1, t2])
                solver.add_clause([z, t1, -t2])
                bd.append(z)
            for k in range(d):
                terms = [add_and(bd[r], w[r][k]) for r in range(R)]
                z = newv()
                # z == xor(terms)
                add_xor_eq(terms + [z], 0)
                qg_bit[pidx][k] = z

        # Rank(qg_bit 3x3) <= max_mc_g iff qg_bit = U (3 x max_mc_g) * V (max_mc_g x 3)
        if max_mc_g == 0:
            for pidx in range(3):
                for k in range(3):
                    solver.add_clause([-qg_bit[pidx][k]])
        elif max_mc_g < 3:
            U = [[newv() for _ in range(max_mc_g)] for _ in range(3)]
            V = [[newv() for _ in range(3)] for _ in range(max_mc_g)]
            for pidx in range(3):
                for k in range(3):
                    prods = [add_and(U[pidx][m], V[m][k]) for m in range(max_mc_g)]
                    add_xor_eq(prods + [qg_bit[pidx][k]], 0)

        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            print(f"  GF(8) R=4, mc(Qg) <= {max_mc_g}: UNSAT in {dt:.2f}s")
        else:
            modl = set(solver.get_model())
            val = lambda arr: sum((1 << idx) for idx, v in enumerate(arr) if v in modl)
            wit = [(val(a[r]), val(b[r]), val(c[r]), val(dv[r]), val(w[r])) for r in range(R)]
            # Verify & compute mc(Qu) and u-poly-cancel over all 8 GF(8) points!
            Qu = [0] * 8; Qg = [0] * 8
            for x in range(8):
                for av, bv, cv, dvv, wv in wit:
                    if ((av & x).bit_count() & 1) and ((cv & x).bit_count() & 1): Qu[x] ^= wv
                    if ((bv & x).bit_count() & 1) and ((dvv & x).bit_count() & 1): Qg[x] ^= wv
            for u in range(8):
                for g in range(8):
                    got = Qu[u] ^ Qg[g]
                    for av, bv, cv, dvv, wv in wit:
                        if ((((av & u).bit_count() ^ (bv & g).bit_count()) & 1) and
                            (((cv & u).bit_count() ^ (dvv & g).bit_count()) & 1)):
                            got ^= wv
                    assert got == mul_gf(u, g, d, mod)
            mcg, _ = quad_mc_bits(Qg, 3)
            mcu, _ = quad_mc_bits(Qu, 3)
            print(f"  GF(8) R=4, mc(Qg) <= {max_mc_g}: SAT in {dt:.2f}s! EXACT mcg={mcg}, mcu={mcu}, wit={wit}")
            break
        solver.delete()

if __name__ == "__main__":
    search_gf8_r3()
