# SPDX-License-Identifier: Apache-2.0
"""Exact SAT & linear-algebra exploration of Polarized Multiplication over GF(16) (R=5) and GF(8) (R=4):
  1. Check u_poly_rank(S) = dim(span_{p in S} Qu(a + p*b)) for subsets S of GF(16) of size m=3,5,7,9,11,13,15,16
     on 8c91f323's CROSS_GF16_5 witness!
  2. Test SAT for GF(16) R=5 with mc(Qg) <= 3 (and mc(Qg) <= 2, mc(Qu) <= 3)!
  3. Test SAT for GF(16) R=5 minimizing dim(span_{p in GF(16)} Qu(a + p*b))!
  4. Check GF(8) R=4 u_poly_rank over all 8 points of GF(8) and lifted cost on GF(2^12) (7 places)!
"""
import time
import itertools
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

def gf2_rank(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            x = min(x, x ^ b)
        if x:
            bas.append(x)
    return len(bas)

def eval_quad_forms(fn, nbits, outbits):
    """Return list of outbits quadratic-form bitmasks over C(nbits, 2) pairs."""
    pairs = [(i, j) for i in range(nbits) for j in range(i + 1, nbits)]
    f0 = fn(0)
    f1 = [fn(1 << i) for i in range(nbits)]
    vecs = [0] * outbits
    for idx, (i, j) in enumerate(pairs):
        diff = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
        for k in range(outbits):
            if (diff >> k) & 1:
                vecs[k] |= 1 << idx
    return vecs

def analyze_witness(name, wit, deg, mod):
    N = 1 << deg
    Qu = [0] * N
    Qg = [0] * N
    for x in range(N):
        vu = vg = 0
        for a, b, c, d, w in wit:
            if ((a & x).bit_count() & 1) and ((c & x).bit_count() & 1): vu ^= w
            if ((b & x).bit_count() & 1) and ((d & x).bit_count() & 1): vg ^= w
        Qu[x], Qg[x] = vu, vg
    # Verify
    for u in range(N):
        for g in range(N):
            got = Qu[u] ^ Qg[g]
            for a, b, c, d, w in wit:
                if ((((a & u).bit_count() ^ (b & g).bit_count()) & 1) and
                    (((c & u).bit_count() ^ (d & g).bit_count()) & 1)):
                    got ^= w
            assert got == mul_gf(u, g, deg, mod)
    qu_r = gf2_rank(eval_quad_forms(lambda x: Qu[x], deg, deg))
    qg_r = gf2_rank(eval_quad_forms(lambda x: Qg[x], deg, deg))
    # Per-p quadratic form vectors on (a, b) in F_2^{2*deg}
    q_by_p = []
    for p in range(N):
        q_by_p.append(eval_quad_forms(lambda x, p=p: Qu[(x & (N - 1)) ^ mul_gf(p, x >> deg, deg, mod)], 2 * deg, deg))
    full_r = gf2_rank([v for qv in q_by_p for v in qv])
    print(f"=== {name} (GF(2^{deg}), R={len(wit)}) ===")
    print(f"  quad_rank(Qu)={qu_r}, quad_rank(Qg)={qg_r}, full_u_poly_rank(all {N} pts)={full_r}")
    # Check subspaces and best subsets of size m!
    if deg == 4:
        # Subfield GF(4) = {0, 1, w, w^2}
        w4 = next(x for x in range(2, 16) if (mul_gf(x, x, 4, mod) ^ x ^ 1) == 0)
        gf4 = [0, 1, w4, mul_gf(w4, w4, 4, mod)]
        print(f"  p in GF(4) (4 pts): rank = {gf2_rank([v for p in gf4 for v in q_by_p[p]])}")
        # Check all 3-dim linear subspaces (size 8) and affine 3-spaces (size 8)
        best8 = 99
        best8_S = None
        for m in range(1, 16):
            S = [p for p in range(16) if ((p & m).bit_count() & 1) == 0]
            r = gf2_rank([v for p in S for v in q_by_p[p]])
            if r < best8: best8, best8_S = r, S
            S2 = [p for p in range(16) if ((p & m).bit_count() & 1) == 1]
            r2 = gf2_rank([v for p in S2 for v in q_by_p[p]])
            if r2 < best8: best8, best8_S = r2, S2
        print(f"  best 8-pt affine hyperplane: rank = {best8}, S = {best8_S}")
        # Check best 7-pt subset (drop 1 from best8) and best 5-pt subset
        best7 = min(gf2_rank([v for p in best8_S if p != drop for v in q_by_p[p]]) for drop in best8_S)
        print(f"  best 7-pt inside best8: rank = {best7} (u_cancel = {5*3*best7} vs 240 -> m=7 xform3 = {95*7 + 5*3*best7} vs 882!)")
        # Check 4-pt linear subspaces (35 of them)
        best4 = 99
        for a in range(1, 16):
            for b in range(a + 1, 16):
                S = [0, a, b, a ^ b]
                r = gf2_rank([v for p in S for v in q_by_p[p]])
                if r < best4: best4 = r
        print(f"  best 4-pt 2-dim subspace: rank = {best4}")
        # Check best 5-pt subset (4-pt subspace + 1)
        best5 = 99
        for a in range(1, 16):
            for b in range(a + 1, 16):
                S = [0, a, b, a ^ b]
                for c in range(1, 16):
                    if c not in S:
                        r = gf2_rank([v for p in S + [c] for v in q_by_p[p]])
                        if r < best5: best5 = r
        print(f"  best 5-pt subset: rank = {best5} (m=5 xform3 = {95*5 + 5*3*best5} vs 630!)")
        # Also check degree-2 polynomial u(p) = u0 + p*u1 + p^2*u2!
        q2_by_p = []
        for p in range(16):
            p2 = mul_gf(p, p, 4, mod)
            # Only need 12-bit input (u0, u1, u2) -> 66 pairs
            fn = lambda x, p=p, p2=p2: Qu[(x & 15) ^ mul_gf(p, (x >> 4) & 15, 4, mod) ^ mul_gf(p2, x >> 8, 4, mod)]
            q2_by_p.append(eval_quad_forms(fn, 12, 4))
        deg2_r = gf2_rank([v for qv in q2_by_p for v in qv])
        print(f"  deg-2 polynomial u0 + p*u1 + p^2*u2 over all 16 pts: quad_rank = {deg2_r} ({5*deg2_r} CCX/poly!)")
    elif deg == 3:
        # Check 4-pt subspace
        best4 = min(gf2_rank([v for p in range(8) if ((p & m).bit_count() & 1) == 0 for v in q_by_p[p]]) for m in range(1, 8))
        print(f"  GF(8) best 4-pt hyperplane: rank = {best4}")
        print(f"  GF(8) lifted to GF(2^12) (7 places): 3-way xform on m<=7 pts = {7*(4*3)}*m + {7*2}*m + {7*3*full_r} = {98}*m + {21*full_r} vs 126*m")

def sat_gf16_r5(max_rank_qg=3, max_rank_qu=4, timeout_s=30):
    """SAT-solve GF(16) R=5 with quad_rank(Qg) <= max_rank_qg and quad_rank(Qu) <= max_rank_qu!"""
    d, mod, R = 4, 0x13, 5
    T = [[[((mul_gf(1 << i, 1 << j, d, mod) >> k) & 1) for k in range(d)] for j in range(d)] for i in range(d)]
    t0 = time.time()
    solver = Cadical195()
    nxt = [1]
    def newv():
        v = nxt[0]; nxt[0] += 1; return v
    def add_and(x, y):
        z = newv()
        solver.add_clause([-z, x]); solver.add_clause([-z, y]); solver.add_clause([z, -x, -y])
        return z
    def add_xor2(x, y):
        z = newv()
        solver.add_clause([-z, x, y]); solver.add_clause([-z, -x, -y])
        solver.add_clause([z, -x, y]); solver.add_clause([z, x, -y])
        return z
    def add_xor_eq(lits, rhs):
        cur = lits[0]
        for nl in lits[1:]:
            cur = add_xor2(cur, nl)
        solver.add_clause([cur if rhs else -cur])

    a = [[newv() for _ in range(d)] for _ in range(R)]
    b = [[newv() for _ in range(d)] for _ in range(R)]
    c = [[newv() for _ in range(d)] for _ in range(R)]
    dv = [[newv() for _ in range(d)] for _ in range(R)]
    w = [[newv() for _ in range(d)] for _ in range(R)]

    # Symmetry breaking on w: w[0..3] must span F_2^4 (since 5 terms span 4 bits, pick 4 linearly independent!)
    # Wait: even simpler, by GL(4,2) invariance of outputs? NO, mul16 isn't invariant under arbitrary GL(4,2),
    # ONLY under multiplication by c in GF(16)* (15-element group) and Frobenius (4 elements).
    # Don't over-constrain w, just enforce w[0] != 0 and w[0] < w[1] < ...? No, w_r can repeat! Leave free!

    for i in range(d):
        for j in range(d):
            xr = [add_xor2(add_and(a[r][i], dv[r][j]), add_and(c[r][i], b[r][j])) for r in range(R)]
            for k in range(d):
                add_xor_eq([add_and(xr[r], w[r][k]) for r in range(R)], T[i][j][k])

    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)] # 6 pairs
    def constrain_quad_rank(p_arr, q_arr, max_r):
        if max_r >= 4:
            return
        mat = [[None] * d for _ in range(6)]
        for pidx, (i, j) in enumerate(pairs):
            bd = [add_xor2(add_and(p_arr[r][i], q_arr[r][j]), add_and(p_arr[r][j], q_arr[r][i])) for r in range(R)]
            for k in range(d):
                z = newv()
                add_xor_eq([add_and(bd[r], w[r][k]) for r in range(R)] + [z], 0)
                mat[pidx][k] = z
        if max_r == 0:
            for pidx in range(6):
                for k in range(d):
                    solver.add_clause([-mat[pidx][k]])
        else:
            U = [[newv() for _ in range(max_r)] for _ in range(6)]
            V = [[newv() for _ in range(d)] for _ in range(max_r)]
            for pidx in range(6):
                for k in range(d):
                    add_xor_eq([add_and(U[pidx][m], V[m][k]) for m in range(max_r)] + [mat[pidx][k]], 0)

    constrain_quad_rank(b, dv, max_rank_qg)
    constrain_quad_rank(a, c, max_rank_qu)

    # Solve with conflict budget / time limit via interrupt
    import threading
    timer = threading.Timer(timeout_s, solver.interrupt)
    timer.start()
    sat = solver.solve_limited(expect_interrupt=True)
    timer.cancel()
    dt = time.time() - t0
    if sat is True:
        modl = set(solver.get_model())
        val = lambda arr: sum((1 << idx) for idx, v in enumerate(arr) if v in modl)
        wit = [(val(a[r]), val(b[r]), val(c[r]), val(dv[r]), val(w[r])) for r in range(R)]
        print(f"GF(16) R=5 (qg<={max_rank_qg}, qu<={max_rank_qu}): SAT in {dt:.2f}s! wit={wit}")
        analyze_witness(f"SAT_GF16_qg{max_rank_qg}_qu{max_rank_qu}", wit, 4, 0x13)
    elif sat is False:
        print(f"GF(16) R=5 (qg<={max_rank_qg}, qu<={max_rank_qu}): UNSAT in {dt:.2f}s!")
    else:
        print(f"GF(16) R=5 (qg<={max_rank_qg}, qu<={max_rank_qu}): TIMEOUT ({timeout_s}s)")
    solver.delete()

if __name__ == "__main__":
    CROSS_GF16_5 = [
        (15, 11, 11, 15, 13),
        (3, 3, 9, 10, 3),
        (1, 13, 12, 12, 11),
        (5, 5, 2, 7, 2),
        (8, 6, 14, 14, 7),
    ]
    analyze_witness("CROSS_GF16_5 (8c91f323)", CROSS_GF16_5, 4, 0x13)
    WIT_GF8_4 = [(5, 4, 3, 6, 7), (1, 7, 7, 2, 2), (4, 3, 5, 7, 3), (4, 6, 3, 3, 6)]
    analyze_witness("WIT_GF8_4 (ours)", WIT_GF8_4, 3, 0xB)
    print("\n--- Testing SAT for GF(16) R=5 with quad_rank(Qg) <= 3 ---")
    sat_gf16_r5(max_rank_qg=3, max_rank_qu=4, timeout_s=25)
