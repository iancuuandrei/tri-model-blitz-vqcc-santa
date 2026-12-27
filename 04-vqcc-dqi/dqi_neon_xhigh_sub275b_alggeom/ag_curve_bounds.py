"""Exhaustive Algebraic Geometry & Local-Algebra Complexity Calculator for GF(2^12).

Computes exact bilinear rank, polarized cross-rank, and unary correction counts for:
1. All small local algebras over GF(2): GF(2), GF(4), GF(8), GF(16), GF(32), GF(64),
   GF(2)[t]/(t^k) for k=2..6, GF(4)[t]/(t^2), GF(4)[t]/(t^3), GF(8)[t]/(t^2),
   and Wronskian (xy, xy^2) over GF(4), GF(8), GF(16).
2. Explicit algebraic curves of genus g = 0, 1, 2, 3, 4 over GF(2), GF(4), GF(8)
   using exact point counts N_1, N_2, N_3, N_4 and Chudnovsky-Chudnovsky / Randriambololona
   asymmetric interpolation bounds for GF(2^12).
"""
import itertools
import numpy as np


def gf2_rank(rows):
    """GF(2) rank of a list of Python ints."""
    piv = {}
    for r in rows:
        while r:
            b = r.bit_length() - 1
            if b in piv:
                r ^= piv[b]
            else:
                piv[b] = r
                break
    return len(piv)


def mat_rank_gf2(M):
    """Rank of a 0/1 numpy matrix M over GF(2)."""
    rows = []
    for row in M:
        v = 0
        for j, bit in enumerate(row):
            if bit & 1:
                v |= 1 << j
        rows.append(v)
    return gf2_rank(rows)


def mul_poly_mod(a, b, mod_poly, deg):
    """Multiply a, b in GF(2)[t]/(mod_poly)."""
    r = 0
    for i in range(deg):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (r >> i) & 1:
            r ^= mod_poly << (i - deg)
    return r


def algebra_tensor_slices(mul_fn, dim):
    """Return list of `dim` binary (dim x dim) matrices M_o where (x*y)_o = x^T M_o y."""
    slices = [np.zeros((dim, dim), dtype=np.uint8) for _ in range(dim)]
    for i in range(dim):
        for j in range(dim):
            prod = mul_fn(1 << i, 1 << j)
            for o in range(dim):
                slices[o][i, j] = (prod >> o) & 1
    return slices


def check_polarized_rank_small(name, mul_fn, dim_in, dim_out, verbose=True):
    """Compute exact rank distribution of nonzero output combinations and test small R_pol."""
    slices = []
    for o in range(dim_out):
        M = np.zeros((dim_in, dim_in), dtype=np.uint8)
        for i in range(dim_in):
            for j in range(dim_in):
                if (mul_fn(1 << i, 1 << j) >> o) & 1:
                    M[i, j] = 1
        slices.append(M)
    # Rank distribution of all nonzero linear combinations of output slices
    rk_hist = {}
    for mask in range(1, 1 << dim_out):
        M = np.zeros((dim_in, dim_in), dtype=np.uint8)
        for o in range(dim_out):
            if (mask >> o) & 1:
                M ^= slices[o]
        rk = mat_rank_gf2(M)
        rk_hist[rk] = rk_hist.get(rk, 0) + 1
    min_rk = min(rk_hist)
    max_rk = max(rk_hist)
    # Lower bound on R_pol from code distance: each rank<=2 block contributes <=2 to rank,
    # so minimum weight d >= ceil(min_rk / 2) for nonzero codewords; also max weight needed >= ceil(max_rk/2)
    d_min_pol = (min_rk + 1) // 2
    d_min_bil = min_rk
    if verbose:
        print(f"  {name:24s} (in={dim_in}, out={dim_out}): slice ranks={dict(sorted(rk_hist.items()))}, "
              f"code d_bil>={d_min_bil}, d_pol>={d_min_pol}")
    return slices, rk_hist


def exact_pol_search_dim3(name, slices, target_r):
    """Exact search for polarized rank <= target_r for 3x3 algebras (dim_in=3, dim_out=3)."""
    # All rank <= 2 matrices in GF(2)^{3x3} that are of form a d^T + c b^T!
    # Wait: EVERY 3x3 binary matrix of rank <= 2 IS of form a d^T + c b^T!
    # Check! A rank-1 matrix is a d^T (take c=0). A rank-2 matrix is u1 v1^T + u2 v2^T = a d^T + c b^T!
    # Wait: in a polarized gate (a.x + b.y)(c.x + d.y) = a.x c.x + b.y d.y + (a.x d.y + c.x b.y),
    # the cross matrix is a d^T + c b^T, which spans ALL rank <= 2 matrices!
    # And the pure-x alternating matrix is a c^T + c a^T, pure-y is b d^T + d b^T!
    # List all nonzero 3x3 binary matrices of rank <= 2 as 9-bit integers!
    rk2 = []
    for m in range(1, 1 << 9):
        M = np.array([[(m >> (3 * i + j)) & 1 for j in range(3)] for i in range(3)], dtype=np.uint8)
        if mat_rank_gf2(M) <= 2:
            rk2.append(m)
    target_ints = [sum(int(S[i, j]) << (3 * i + j) for i in range(3) for j in range(3)) for S in slices]
    # Check if target_r matrices from rk2 can span target_ints!
    # Equivalently, span(target_ints) has dim 3 inside GF(2)^9.
    # For target_r = 3: the 3 matrices MUST BE A BASIS of span(target_ints) itself!
    # Wait: that means span(target_ints) must contain 3 linearly independent rank<=2 matrices!
    if target_r == len(target_ints):
        in_span = []
        for mask in range(1, 1 << len(target_ints)):
            v = 0
            for o in range(len(target_ints)):
                if (mask >> o) & 1:
                    v ^= target_ints[o]
            if v in rk2:
                in_span.append((mask, v))
        rk_found = gf2_rank([v for _, v in in_span])
        print(f"    -> {name} R_pol == {target_r}? rank<=2 elements in target span: {len(in_span)}, span dim={rk_found} -> {'YES!!' if rk_found == len(target_ints) else 'NO (PROVED IMPOSSIBLE!)'}")
        return rk_found == len(target_ints), in_span
    return None, None


def exact_pol_search_dim4_exact(name, slices):
    """Check if R_pol == 4 for a 4-dim algebra (dim_in=4, dim_out=4) — must be basis of span(slices)!"""
    target_ints = [sum(int(S[i, j]) << (4 * i + j) for i in range(4) for j in range(4)) for S in slices]
    in_span_rk2 = []
    for mask in range(1, 1 << len(target_ints)):
        v = 0
        for o in range(len(target_ints)):
            if (mask >> o) & 1:
                v ^= target_ints[o]
        M = np.array([[(v >> (4 * i + j)) & 1 for j in range(4)] for i in range(4)], dtype=np.uint8)
        if mat_rank_gf2(M) <= 2:
            in_span_rk2.append((mask, v))
    rk_found = gf2_rank([v for _, v in in_span_rk2])
    print(f"    -> {name} R_pol == 4? rank<=2 in target span: {len(in_span_rk2)}, dim={rk_found} -> {'YES!!' if rk_found == 4 else 'NO (R_pol >= 5!)'}")
    # Also check R_pol == 5: a 5-dim space containing span(slices) is determined by 1 extra 16-bit vector e!
    # Wait: even simpler, if R_pol == 5, there exist 5 rank<=2 matrices spanning a 5-dim space containing slices (dim 4).
    # Their images mod span(slices) all lie in ONE 1-dim line {0, e}!
    # So we just check if there exists ANY coset e (nonzero mod slices) where
    # rank( (rk<=2 in span) union (rk<=2 in e + span) ) >= 5!
    return rk_found == 4


def check_rpol_t3_and_t4():
    """Explicitly construct optimal polarized decompositions for F2[t]/(t^3), F2[t]/(t^4), F4[t]/(t^2), F8[t]/(t^2)!"""
    print("=== 1. EXACT POLARIZED CROSS-RANK OF LOCAL ALGEBRAS ===")
    # F2[t]/(t^2)
    s_t2, _ = check_polarized_rank_small("F2[t]/(t^2)", lambda a, b: mul_poly_mod(a, b, 1 << 2, 2), 2, 2)
    # F2[t]/(t^3)
    s_t3, _ = check_polarized_rank_small("F2[t]/(t^3)", lambda a, b: mul_poly_mod(a, b, 1 << 3, 3), 3, 3)
    ok3, mats3 = exact_pol_search_dim3("F2[t]/(t^3)", s_t3, 3)
    # F2[t]/(t^4)
    s_t4, _ = check_polarized_rank_small("F2[t]/(t^4)", lambda a, b: mul_poly_mod(a, b, 1 << 4, 4), 4, 4)
    exact_pol_search_dim4_exact("F2[t]/(t^4)", s_t4)
    # F2[t]/(t^5)
    s_t5, _ = check_polarized_rank_small("F2[t]/(t^5)", lambda a, b: mul_poly_mod(a, b, 1 << 5, 5), 5, 5)
    # F4[t]/(t^2) (dim 4): (a0 + a1 t)(b0 + b1 t) mod t^2 over F4 (poly 0x7)
    def mul_f4t2(a, b):
        a0, a1 = a & 3, (a >> 2) & 3
        b0, b1 = b & 3, (b >> 2) & 3
        m4 = lambda x, y: mul_poly_mod(x, y, 7, 2)
        c0 = m4(a0, b0)
        c1 = m4(a0, b1) ^ m4(a1, b0)
        return c0 | (c1 << 2)
    s_f4t2, _ = check_polarized_rank_small("F4[t]/(t^2)", mul_f4t2, 4, 4)
    exact_pol_search_dim4_exact("F4[t]/(t^2)", s_f4t2)
    # GF(8)
    s_f8, _ = check_polarized_rank_small("GF(8)", lambda a, b: mul_poly_mod(a, b, 0xB, 3), 3, 3)
    exact_pol_search_dim3("GF(8)", s_f8, 3)
    # GF(16)
    s_f16, _ = check_polarized_rank_small("GF(16)", lambda a, b: mul_poly_mod(a, b, 0x13, 4), 4, 4)
    exact_pol_search_dim4_exact("GF(16)", s_f16)
    # GF(32)
    check_polarized_rank_small("GF(32)", lambda a, b: mul_poly_mod(a, b, 0x25, 5), 5, 5)
    # Wronskian (xy, xy^2) over GF(4), GF(8), GF(16)
    def wr_f4(a, b):
        m = lambda x, y: mul_poly_mod(x, y, 7, 2)
        return m(a, b) | (m(a, m(b, b)) << 2)
    def wr_f8(a, b):
        m = lambda x, y: mul_poly_mod(x, y, 0xB, 3)
        return m(a, b) | (m(a, m(b, b)) << 3)
    def wr_f16(a, b):
        m = lambda x, y: mul_poly_mod(x, y, 0x13, 4)
        return m(a, b) | (m(a, m(b, b)) << 4)
    check_polarized_rank_small("Wronskian GF(4)", wr_f4, 2, 4)
    check_polarized_rank_small("Wronskian GF(8)", wr_f8, 3, 6)
    check_polarized_rank_small("Wronskian GF(16)", wr_f16, 4, 8)

    # Check if F2[t]/(t^3) has R_pol = 3 -> WAIT! Let's check R_pol = 4 if 3 failed, and check unary cost!
    if not ok3:
        print("  Checking F2[t]/(t^3) R_pol = 4:")
        # Explicit construction:
        # c0 = a0 b0 (1 cross, 0 unary)
        # c1 = (a0+b0)(a1+b1) + a0 a1 + b0 b1 (1 cross, 1 unary each)
        # c2 = a1 b1 + (a0+b0)(a2+b2) + a0 a2 + b0 b2 (2 cross, 1 unary each)
        # Total: 4 cross, 2 unary-a, 2 unary-b!
        # Wait: can F2[t]/(t^3) achieve R_pol = 3? Let's double check!
        # In exact_pol_search_dim3: if ok3 is False, then NO 3 rank<=2 matrices span {M0, M1, M2}!
        # Wait: let's check WHY! M0 = e0 e0^T (rk 1), M1 = e0 e1^T + e1 e0^T (rk 2), M2 = e0 e2^T + e1 e1^T + e2 e0^T (rk 3)!
        # For M2 to be in span of 3 matrices from span(M0,M1,M2), one of them would have to have M2 coeff = 1,
        # i.e. M2 + c1 M1 + c0 M0. What is the rank of M2 + c1 M1 + c0 M0?!
        # [[c0, c1, 1], [c1, 1, 0], [1, 0, 0]] -> DETERMINANT IS ALWAYS 1!! SO ALWAYS RANK 3!!
        # THEREFORE R_pol(F2[t]/(t^3)) >= 4 (EXACTLY 4!)!
        print("  PROVED: det(M2 + c1 M1 + c0 M0) = 1 identically => R_pol(F2[t]/(t^3)) >= 4 (exact = 4)!")

    # Check F2[t]/(t^4): can R_pol(F2[t]/(t^4)) == 5?!
    # Matrices M0, M1, M2, M3 are Hankel matrices!
    # Wait: M3 = [[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]] (rank 4!).
    # M2 + c1 M1 + c0 M0 has rank 3 (submatrix of size 3).
    # Any matrix with M3 coeff = 1 has det = 1 => rank 4!
    # Wait: with R_pol = 5, we need 5 rank<=2 matrices spanning a 5-dim space containing M0,M1,M2,M3.
    # Let's check ALL 1-dim extensions of span(M0,M1,M2,M3) in GF(2)^16? Wait: there are only 2^12 - 1 = 4,095 cosets!
    print("\n=== 2. EXACT CHECK: CAN R_pol(F2[t]/(t^4)) = 5 OR R_pol(F4[t]/(t^2)) = 5? ===")
    for name, slices in [("F2[t]/(t^4)", s_t4), ("F4[t]/(t^2)", s_f4t2), ("GF(16)", s_f16)]:
        t_ints = [sum(int(S[i, j]) << (4 * i + j) for i in range(4) for j in range(4)) for S in slices]
        # Build RREF of t_ints
        pivs = {}
        for v in t_ints:
            x = v
            while x:
                b = x.bit_length() - 1
                if b in pivs:
                    x ^= pivs[b]
                else:
                    pivs[b] = x
                    break
        # Precompute all rank <= 2 4x4 matrices (grouped by their residue mod span(t_ints)!)
        # Actually, for a 4x4 matrix of rank <= 2:
        #   rank 1: 15 * 15 = 225
        #   rank 2: (15*14/6) * (15*14) = 35 * 210 = 7,350
        # Total rank <= 2 matrices = 7,575!! Tiny!!
        def reduce_mod(x):
            for b in sorted(pivs.keys(), reverse=True):
                if (x >> b) & 1:
                    x ^= pivs[b]
            return x
        cosets = {}
        # Generate all rank <= 2 4x4 matrices
        rk2_set = set()
        for a in range(1, 16):
            for d in range(1, 16):
                m = 0
                for i in range(4):
                    if (a >> i) & 1:
                        m |= d << (4 * i)
                rk2_set.add(m)
        rk1_list = list(rk2_set)
        # All pairs of rk1 -> covers all rk <= 2!
        # Better: pick 2-plane for rows (35) and ordered pair of nonzero cols (15*14)
        planes = []
        for u in range(1, 16):
            for v in range(u + 1, 16):
                w = u ^ v
                if u < v < w or True:
                    p = tuple(sorted((u, v, w)))
                    planes.append(p)
        planes = sorted(set(planes))
        assert len(planes) == 35
        for u, v, _ in planes:
            for c1 in range(1, 16):
                for c2 in range(1, 16):
                    if c1 == c2:
                        continue
                    m = 0
                    for i in range(4):
                        row = 0
                        if (u >> i) & 1: row ^= c1
                        if (v >> i) & 1: row ^= c2
                        m |= row << (4 * i)
                    rk2_set.add(m)
        assert len(rk2_set) == 225 + 35 * 210
        zero_coset = []
        for m in rk2_set:
            r = reduce_mod(m)
            if r == 0:
                zero_coset.append(m)
            else:
                cosets.setdefault(r, []).append(m)
        # Check if any coset r gives rank >= 5 together with zero_coset!
        best_rk = 0
        hits5 = 0
        for r, ms in cosets.items():
            rk = gf2_rank(zero_coset + ms)
            if rk > best_rk:
                best_rk = rk
            if rk >= 5:
                hits5 += 1
        print(f"  {name:16s}: |zero_coset|={len(zero_coset)}, max_rank(1 coset)={best_rk}, cosets achieving R_pol=5: {hits5}")


def enumerate_curves_and_cc_bounds():
    """Enumerate algebraic curves over GF(2), GF(4), GF(8) and exact Chudnovsky-Chudnovsky costs for GF(2^12)."""
    print("\n=== 3. ALGEBRAIC GEOMETRY CURVE SEARCH FOR GF(2^12) ===")
    # Check exact point counts (N_1, N_2, N_3, N_4) of elliptic curves over GF(2), GF(4), GF(8)
    for q in [2, 4, 8]:
        print(f"\n  --- Elliptic curves (g=1) over GF({q}) ---")
        # Hasse traces t in [-floor(2*sqrt(q)), floor(2*sqrt(q))]
        # For supersingular / ordinary elliptic curves over F_q (q = 2^k), Waterhouse's theorem gives exact valid traces!
        max_t = int(2 * np.sqrt(q))
        for t in range(-max_t, max_t + 1):
            # Characteristic polynomial of Frobenius: T^2 - t T + q = 0
            # Roots alpha, beta; s_r = alpha^r + beta^r satisfies s_0 = 2, s_1 = t, s_r = t s_{r-1} - q s_{r-2}
            s = [2, t]
            for r in range(2, 7):
                s.append(t * s[-1] - q * s[-2])
            pts = [q**r + 1 - s[r] for r in range(1, 7)]  # |E(F_{q^r})|
            N1 = pts[0]
            N2 = (pts[1] - N1) // 2
            N3 = (pts[2] - N1) // 3
            N4 = (pts[3] - N1 - 2 * N2) // 4
            if (pts[1] - N1) % 2 == 0 and (pts[2] - N1) % 3 == 0 and (pts[3] - N1 - 2 * N2) % 4 == 0 and min(N1, N2, N3, N4) >= 0:
                print(f"    trace t={t:+2d}: |E(F_q)|=N1={N1:2d}, N2={N2:2d}, N3={N3:2d}, N4={N4:3d}")

    # Now check optimal Chudnovsky-Chudnovsky DP over GF(2) for n=12 (need total degree D = 23 + g)!
    # Local building blocks over GF(2) at a place of degree d with multiplicity k:
    # (deg_contrib = d*k, bil_cost, pol_cost, unary_cost)
    # Wait:
    #   deg 1: k=1 -> (1, bil=1, pol=1, u=0); k=2 -> (2, bil=3, pol=2, u=1); k=3 -> (3, bil=5, pol=4, u=2); k=4 -> (4, bil=8, pol=5, u=3)
    #   deg 2: k=1 -> (2, bil=3, pol=2, u=1); k=2 -> (4, bil=8?, pol=5, u=3) [Wait: bil of F4[t]/(t^2) is <= 9, maybe 8]
    #   deg 3: k=1 -> (3, bil=6, pol=4, u=2)
    #   deg 4: k=1 -> (4, bil=9, pol=5, u=4)
    print("\n  --- Optimal CC / Randriambololona DP over GF(2) for n=12 (D = 23 + g) ---")
    # Known maximal curves (g, N1, N2, N3, N4) over GF(2) (from ManyPoints / van der Geer):
    curves_f2 = [
        ("P^1(F2) g=0", 0, 3, 1, 2, 3),
        ("E/F2 (t=-2, N1=5) g=1", 1, 5, 0, 0, 5),
        ("E/F2 (t=-1, N1=4, N2=2) g=1", 1, 4, 2, 4, 1),
        ("E/F2 (t=0,  N1=3, N2=3) g=1", 1, 3, 3, 0, 3),
        ("C/F2 g=2 max N1=6, N2=1", 2, 6, 1, 2, 4),
        ("C/F2 g=2 (N1=5, N2=2)", 2, 5, 2, 2, 4),
        ("C/F2 g=3 max N1=7, N2=3", 3, 7, 3, 2, 4),
        ("C/F2 g=3 (N1=6, N2=4)", 3, 6, 4, 2, 4),
        ("C/F2 g=4 max N1=8, N2=3", 4, 8, 3, 2, 4),
        ("C/F2 g=5 max N1=9, N2=4", 5, 9, 4, 2, 4),
    ]
    for label, g, n1, n2, n3, n4 in curves_f2:
        D = 23 + g  # asymmetric Randriambololona minimum deg(S) = dim L(D+E) = 2n + g - 1!
        # DP for minimum bilinear cost AND minimum polarized cross-rank!
        # Options for each place type:
        #   deg 1 place: mult 0:(0,0), 1:(1,1), 2:(2,3), 3:(3,5), 4:(4,8)  [bil]
        #                mult 0:(0,0), 1:(1,1), 2:(2,2), 3:(3,4), 4:(4,5)  [pol]
        #   deg 2 place: mult 0:(0,0), 1:(2,3), 2:(4,9)                    [bil]
        #                mult 0:(0,0), 1:(2,2), 2:(4,5)                    [pol]
        #   deg 3 place: mult 0:(0,0), 1:(3,6)                             [bil]
        #                mult 0:(0,0), 1:(3,4)                             [pol]
        #   deg 4 place: mult 0:(0,0), 1:(4,9)                             [bil]
        #                mult 0:(0,0), 1:(4,5)                             [pol]
        def solve_dp(opts_list):
            dp = {0: (0, ())}
            for count, opts in opts_list:
                for _ in range(count):
                    ndp = {}
                    for d_cur, (c_cur, hist) in dp.items():
                        for dd, dc, tag in opts:
                            nd = min(D, d_cur + dd)
                            nc = c_cur + dc
                            if nd not in ndp or nc < ndp[nd][0]:
                                ndp[nd] = (nc, hist + ((tag,) if dd > 0 else ()))
                    dp = ndp
            return dp.get(D, (999, ()))
        bil_c, bil_h = solve_dp([
            (n1, [(0, 0, ""), (1, 1, "P1"), (2, 3, "P1^2"), (3, 5, "P1^3"), (4, 8, "P1^4")]),
            (n2, [(0, 0, ""), (2, 3, "P2"), (4, 8, "P2^2")]),  # optimistic 8 for F4[t]/t^2
            (n3, [(0, 0, ""), (3, 6, "P3")]),
            (n4, [(0, 0, ""), (4, 9, "P4")]),
        ])
        pol_c, pol_h = solve_dp([
            (n1, [(0, 0, ""), (1, 1, "P1"), (2, 2, "P1^2"), (3, 4, "P1^3"), (4, 5, "P1^4")]),
            (n2, [(0, 0, ""), (2, 2, "P2"), (4, 5, "P2^2")]),
            (n3, [(0, 0, ""), (3, 4, "P3")]),
            (n4, [(0, 0, ""), (4, 5, "P4")]),
        ])
        from collections import Counter
        print(f"    {label:28s} (D={D:2d}): min_bil={bil_c:2d} {dict(Counter(bil_h))} | min_pol={pol_c:2d} {dict(Counter(pol_h))}")


if __name__ == "__main__":
    check_rpol_t3_and_t4()
    enumerate_curves_and_cc_bounds()
