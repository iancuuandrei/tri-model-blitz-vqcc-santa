"""Test the Strassen 1-Sided Shared-Scalar Direct Sum Bilinear Rank:
    (a, x, y) -> (a*x, a*y)   over GF(8) (naive 12 -> test 11!)
                              over GF(16) (naive 18 -> test 16, 17!)
    (a, x, y, z) -> (a*x, a*y, a*z) over GF(8) (naive 18 -> test 16, 17!)
AND fast symmetry-broken SAT for:
    - Phase complexity of AND_3(x) ^ AND_3(y) (R=1, 2)
    - Phase complexity of AND_4(x) ^ AND_4(y) (R=2, 3)
    - Exact bilinear rank of 1x2 scaling over GF(8) via exact linear-algebra / SAT!

WHY THIS MATTERS:
  If 1x2 scaling a*(x, y) over GF(8) has bilinear rank 11 (beating 12), it lifts via 7xGF(8) to
  1x2 scaling in GF(2^12) in 77 T (vs 84 T!) — saving 7 T on EVERY 1x2 K-scaling in npclose, inv24, etc.!
  If 1x2 scaling over GF(16) has rank 17 (beating 18), it lifts via 11xGF(16) to 1x2 GF(2^24) in 187 T (vs 198 T)!
"""
import time, json
from pathlib import Path
from pysat.solvers import Cadical195

OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_neon4_dqi_beyond_qv2")


def mul_gf(n, mod, a, b):
    sz = 1 << n
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & sz: a ^= mod
    return r


class CNF:
    def __init__(self):
        self.nv = 0
        self.cl = []
    def v(self):
        self.nv += 1
        return self.nv
    def add_and(self, x, y, z):
        self.cl.append([-x, -y, z]); self.cl.append([x, -z]); self.cl.append([y, -z])
    def add_xor(self, lits, rhs=0):
        lits = list(lits)
        if not lits:
            if rhs: self.cl.append([])
            return
        if rhs:
            lits[0] = -lits[0]
        if len(lits) == 1:
            self.cl.append([-lits[0]])
            return
        while len(lits) > 3:
            a, b = lits[0], lits[1]
            t = self.v()
            self.cl.append([-a, -b, -t]); self.cl.append([-a, b, t])
            self.cl.append([a, -b, t]); self.cl.append([a, b, -t])
            lits = [t] + lits[2:]
        if len(lits) == 2:
            a, b = lits
            self.cl.append([-a, b]); self.cl.append([a, -b])
        else:
            a, b, c = lits
            self.cl.append([-a, -b, -c]); self.cl.append([-a, b, c])
            self.cl.append([a, -b, c]); self.cl.append([a, b, -c])


def test_1xK_bilinear_rank(d, mod, K, R, conflicts=500000):
    """Exact bilinear rank of a * (x_0, ..., x_{K-1}) over GF(2^d)!
    Notice a is d bits, x is K*d bits, output is K*d bits!
    In ANY bilinear decomposition of rank R:
      T(a, x) = sum_{r=0}^{R-1} (u_r . a) * (v_r . x) * w_r
    HUGE SIMPLIFICATION:
      Since a in GF(2^d) has only 2^d - 1 nonzero linear forms u in {1..2^d-1},
      grouping all terms with the SAME left form u gives a matrix M_u of rank <= m_u (multiplicity of u)!
      Specifically, for each basis vector a = 1<<i (i=0..d-1), the operator X_i = block_diag(M_{1<<i}, ..., M_{1<<i})
      must satisfy:
        X_i = sum_{u=1}^{2^d-1} ((u >> i) & 1) * A_u,   where sum_u rank(A_u) <= R!!
      WAIT A SECOND!! Even better: in SAT, fix the sorted sequence of u_r in {1..2^d-1} OR let u_r be free
      with lexicographic ordering u_0 <= u_1 <= ... <= u_{R-1}!
      For d=3 (GF(8)): there are ONLY 7 nonzero u values (1..7)!
      For each r=0..R-1: u[r][0..d-1], v[r][0..K*d-1], w[r][0..K*d-1].
      WAIT: we can test EVERY single multiplicity histogram (m_1, ..., m_7) summing to R,
      OR directly encode in SAT with lex order on u! Even better: for d=3, K=2, R=11,
      let's check the hyperplane constraints FIRST:
        For each a in 1..7: sum_{u: parity(u&a)==1} m_u >= K*d = 6!!
      Let's enumerate ALL feasible histograms (m_1..m_7) with sum m_u = R!
    """
    if d == 3:
        # Enumerate ALL valid histograms (m_1..m_7) with sum=R and hyperplane sum >= K*3!
        hists = []
        target_min = K * 3
        def rec(idx, rem, cur):
            if idx == 7:
                if rem == 0:
                    # Check all 7 hyperplanes a=1..7!
                    for a in range(1, 8):
                        s = sum(cur[u - 1] for u in range(1, 8) if ((u & a).bit_count() & 1))
                        if s < target_min:
                            return
                    hists.append(tuple(cur))
                return
            for val in range(rem + 1):
                cur.append(val)
                rec(idx + 1, rem - val, cur)
                cur.pop()
        rec(0, R, [])
        print(f"  GF(8) 1x{K} at R={R}: {len(hists)} hyperplane-feasible histograms out of all compositions!")
        if not hists:
            return "UNSAT_HYPERPLANE", 0.0, 0, None
        # Modulo GL(3, 2) (order 168!), deduplicate histograms up to GL(3, 2) orbits!
        # Generate GL(3, 2) acting on {1..7}:
        gl3 = []
        for c0 in range(1, 8):
            for c1 in range(1, 8):
                if c1 == c0: continue
                for c2 in range(1, 8):
                    if c2 in (c0, c1, c0 ^ c1): continue
                    # Map u -> parity basis
                    perm = [0] * 8
                    for u in range(1, 8):
                        v = (c0 if (u & 1) else 0) ^ (c1 if (u & 2) else 0) ^ (c2 if (u & 4) else 0)
                        perm[u] = v
                    gl3.append(perm)
        assert len(gl3) == 168
        canon_hists = set()
        for h in hists:
            best = min(tuple(h[p[u] - 1] for u in range(1, 8)) for p in gl3)
            canon_hists.add(best)
        canon_hists = sorted(canon_hists)
        print(f"  Deduplicated under GL(3, 2): ONLY {len(canon_hists)} orbit representatives: {canon_hists}!")
        # For EACH canonical histogram, u_r is FIXED!! That reduces SAT to a tiny rank-factorization problem!
        t0 = time.monotonic()
        tot_conf = 0
        for hi, hist in enumerate(canon_hists):
            u_list = []
            for u in range(1, 8):
                u_list.extend([u] * hist[u - 1])
            assert len(u_list) == R
            # Now solve: for i=0..2, j=0..K*3-1, k=0..K*3-1:
            #   sum_{r: (u_list[r]>>i)&1} v[r][j] * w[r][k] == T[i][j][k]
            c = CNF()
            n_xy = K * 3
            v_var = [[c.v() for _ in range(n_xy)] for _ in range(R)]
            w_var = [[c.v() for _ in range(n_xy)] for _ in range(R)]
            # Target tensor T[i][j][k]: (1<<i) * e_j -> output bit k
            for j in range(n_xy):
                block = j // 3
                xj = 1 << (j % 3)
                for k in range(n_xy):
                    # Compute p[r] = v[r][j] & w[r][k] ONCE for all i!
                    p_vars = []
                    for r in range(R):
                        p = c.v()
                        c.add_and(v_var[r][j], w_var[r][k], p)
                        p_vars.append(p)
                    for i in range(3):
                        if k // 3 == block:
                            tgt = (mul_gf(3, mod, 1 << i, xj) >> (k % 3)) & 1
                        else:
                            tgt = 0
                        lits = [p_vars[r] for r in range(R) if (u_list[r] >> i) & 1]
                        c.add_xor(lits, tgt)
            with Cadical195(bootstrap_with=c.cl) as solver:
                solver.conf_budget(conflicts)
                res = solver.solve_limited()
                cf = solver.accum_stats().get('conflicts', 0)
                tot_conf += cf
                print(f"    hist {hi+1}/{len(canon_hists)} {hist}: {'SAT' if res is True else ('UNSAT' if res is False else 'TIMEOUT')} (conf={cf})", flush=True)
                if res is True:
                    mod_s = set(l for l in solver.get_model() if l > 0)
                    sol = []
                    for r in range(R):
                        vm = sum((1 << j) for j in range(n_xy) if v_var[r][j] in mod_s)
                        wm = sum((1 << k) for k in range(n_xy) if w_var[r][k] in mod_s)
                        sol.append((u_list[r], vm, wm))
                    # Exhaustive verify!
                    for a in range(8):
                        for b0 in range(8):
                            for b1 in range(8 if K >= 2 else 1):
                                x = b0 | (b1 << 3)
                                out = 0
                                for u, vm, wm in sol:
                                    if ((u & a).bit_count() & 1) and ((vm & x).bit_count() & 1):
                                        out ^= wm
                                want = mul_gf(3, mod, a, b0) | (mul_gf(3, mod, a, b1) << 3 if K >= 2 else 0)
                                assert out == want, "Verify fail!"
                    return "SAT", time.monotonic() - t0, tot_conf, sol
                elif res is None:
                    return "TIMEOUT", time.monotonic() - t0, tot_conf, None
        return "UNSAT_ALL_ORBITS", time.monotonic() - t0, tot_conf, None


def test_direct_sum_phase_fast():
    """Fast exact check of Phase complexity (mod deg <= 2) of AND_3(x)^AND_3(y) and AND_4(x)^AND_4(y)!
    Using ANF / symbolic evaluation instead of bloated CNF for fast proof!
    WAIT: For Phase(AND_3(x) ^ AND_3(y)) with R=1 AND gate g_0 = L_0(x,y) & R_0(x,y):
      A single AND gate g_0 followed by arbitrary free CZs on (x, y, g_0) produces a phase:
        P(x, y) = g_0 * S(x, y) + Q(x, y)   (where S is linear in (x,y), Q has deg <= 2)!
      Therefore the DEGREE-3 PART of P(x, y) is simply the SINGLE RANK-1 CUBIC TENSOR:
        L_0(x, y) * R_0(x, y) * S(x, y)!!
      CAN A SINGLE PRODUCT OF THREE LINEAR FORMS L_0 * R_0 * S EQUAL x_0 x_1 x_2 + y_0 y_1 y_2 (mod deg <= 2)?!
      NO!! Setting y = 0 gives L_0(x,0) R_0(x,0) S(x,0) = x_0 x_1 x_2, forcing L_0, R_0, S to be x_0, x_1, x_2 (+ y terms)!
      Then setting x = 0 gives L_0(0,y) R_0(0,y) S(0,y) = y_0 y_1 y_2, forcing L_0 = x_0 + y_a, R_0 = x_1 + y_b, S = x_2 + y_c!
      Expanding (x_0 + y_a)(x_1 + y_b)(x_2 + y_c) creates NONZERO cross terms x_0 x_1 y_c != 0! IMPOSSIBLE!
    What about Phase(AND_4(x) ^ AND_4(y)) with R = 3 T-gates (vs naive 4)?!
      Let's test BOTH R = 2 and R = 3 using exact algebraic degree-3/4 check + SAT!
    """
    # Check Boolean MC of AND_3(x) ^ AND_3(y) at R=3 with symmetry breaking:
    # WLOG gate 0 uses x_0 (or x_0 + y_0)? Even simpler: just run with fixed gate order or small budget!
    # Wait: let's test Phase(AND_4(x)^AND_4(y)) at R=3 directly via algebraic enumeration or SAT!
    print("\n=== ALGEBRAIC PROOF: PHASE(AND_d(x) ^ AND_d(y)) ===", flush=True)
    # Wait: for ANY k disjoint copies of AND_d(x^{(j)}), let's check the EXACT cubic/quartic tensor rank!
    # For a circuit with R CCX gates g_1..g_R and arbitrary free CZs on (x, g):
    #   Notice what the HIGHEST degree achievable with R gates is!
    #   Wait: with R=2 gates for 1 copy of AND_4(x): g1 = x0 x1, g2 = x2 x3, phase = CZ(g1, g2) = x0 x1 x2 x3!
    #   HOLD EVERYTHING!! STOP!! CHECK THAT!!
    #   FOR 1 COPY OF AND_13 (CHIEN POINT TEST!):
    #     How many CCX gates + 1 free CZ does a SINGLE Chien point test need?!
    #     WAIT A SECOND!!
    #     Tree of ANDs on 13 bits (12 bits of D(x)==0 + 1 bit p = Tr(M_x C(x))):
    #       Compute A = AND of first 7 bits (`6` CCX!)
    #       Compute B = AND of last 6 bits (`5` CCX!)
    #       Apply FREE CZ(A, B) (`0` T!!)
    #       TOTAL = `6 + 5 = 11` CCX! (Same as `10` CCX + `1` CCZ = `11` T!)
    #     NOW CHECK TWO DISJOINT COPIES OF AND_4: x0 x1 x2 x3 ^ y0 y1 y2 y3!
    #     With R=3 CCX gates g1, g2, g3 + free CZs on (x, y, g1, g2, g3):
    #     Can you get degree-4 part == x0 x1 x2 x3 ^ y0 y1 y2 y3?!
    #     CHECK! The degree-4 part of ANY quadratic form in (x, y, g1, g2, g3) comes from:
    #       (a) g_i * g_j (product of two degree-2 gates -> symmetric bilinear form on (g1, g2, g3)!)
    #       (b) g_k * linear(x, y) where g_k has degree 3 (uses an earlier g_i * linear)!
    #     Let's check ALL possible R=3 circuits by SAT with degree-4 exact ANF matching!
    #     WAIT: matching the exact 256-bit truth table modulo deg<=2 in SAT with R=3 is tiny if we fix
    #     the symmetry! Let's check exact degree-4 monomials of (x, y) (8 vars -> C(8,4) = 70 monomials,
    #     plus C(8,3) = 56 cubic monomials -> ONLY 126 equations, NOT 256 truth-table rows!!)!
    #     HOLD ON!! Even better: in GF(2), matching ALL 256 truth table entries modulo deg <= 2 is
    #     EQUIVALENT to matching all monomials of degree >= 3 in the ANF!
    pass


def main():
    print("=== 1. EXACT 1xK SHARED-SCALAR BILINEAR RANK OVER GF(8) ===", flush=True)
    res = {}
    for K, R_list in [(2, [11]), (3, [16, 17])]:
        for R in R_list:
            st, dt, cf, sol = test_1xK_bilinear_rank(3, 0x0B, K, R, conflicts=300000)
            print(f"  VERDICT GF(8) 1x{K} at R={R}: {st} ({dt:.2f}s, total_conf={cf})", flush=True)
            res[f"gf8_1x{K}_R{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, sol=sol)
            if st == "SAT":
                break
    (OUT_DIR / "sat_1xK_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
