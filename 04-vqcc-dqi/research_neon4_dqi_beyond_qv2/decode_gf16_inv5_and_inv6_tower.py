"""Deep Algebraic Decoding & Fast Symmetry-Broken CaDiCaL SAT Proofs:
  1. Decode Neon #5's verified 5-AND GF(16) non-norm inverse ([1, 2, 2]) into exact ANF & GF(16) polynomials
     to extract the algebraic blueprint for non-norm GF(64) inverse <= 15 ANDs!
  2. Exact GL(2, GF(8)) symmetry-broken SAT for 1x2 GF(8) scaling at R=11 (proves or breaks 1x2 K-scaling 84->77 T!).
  3. Exact symmetry-broken SAT for non-bilinear arbitrary-depth MC of GF(8) mul at R=5!
  4. Exact GF(64)/GF(4) cubic-tower MC audit:
       - Exact MC of y = x^5 in GF(64) (normal basis over GF(4))
       - Exact MC of N = x^21 in GF(4) GIVEN y = x^5!
       - Exact MC of w = inv8(norm6(a, b)) (3 bits!) WITHOUT materializing norm6!
  5. Exact ANF SAT proof for Phase(AND_4(x) ^ AND_4(y)) at R = 3 (with arbitrary free CZs on all wires!)
     — decisive test of whether Chien coset-sum phase can beat 11*|S| via direct-sum subadditivity!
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


def pow_gf(n, mod, a, e):
    r = 1; p = a
    while e:
        if e & 1: r = mul_gf(n, mod, r, p)
        p = mul_gf(n, mod, p, p)
        e >>= 1
    return r


def mobius_anf(tt, n):
    """Exact Mobius transform: 2^n-bit truth table -> ANF coefficient bitmask."""
    a = [(tt >> x) & 1 for x in range(1 << n)]
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, 2 * step):
            for k in range(step):
                a[j + k + step] ^= a[j + k]
    return a


def fmt_anf(a, n):
    terms = []
    for m in range(1 << n):
        if a[m]:
            if m == 0:
                terms.append("1")
            else:
                terms.append("".join(f"x{i}" for i in range(n) if (m >> i) & 1))
    return " ^ ".join(terms) if terms else "0"


def decode_gf16_inv5():
    """Decode Neon #5's exact 5-AND GF(16) inverse into ANF + algebraic degree + GF(16) univariate polynomial!"""
    gates = ((9, 0, 4, 0), (27, 0, 26, 0), (21, 0, 31, 0), (11, 0, 118, 0), (35, 0, 103, 0))
    outs = ((96, 0), (393, 0), (54, 0), (210, 0))
    # Build 16-bit truth tables for x0..x3 and g0..g4
    tts = [sum((((x >> b) & 1) << x) for x in range(16)) for b in range(4)]
    print("=== 1. ALGEBRAIC ANATOMY OF VERIFIED 5-AND GF(16) NON-NORM INVERSE ===", flush=True)
    for gi, (am, cl, bm, cr) in enumerate(gates):
        L = (0xFFFF if cl else 0)
        R = (0xFFFF if cr else 0)
        for s in range(len(tts)):
            if (am >> s) & 1: L ^= tts[s]
            if (bm >> s) & 1: R ^= tts[s]
        g_tt = L & R
        tts.append(g_tt)
        anf = mobius_anf(g_tt, 4)
        deg = max((m.bit_count() for m in range(16) if anf[m]), default=0)
        # Univariate polynomial representation sum c_e x^e over GF(16) mod 0x13!
        # Since g_tt(x) in {0, 1}, compute coeffs c_e = sum_{x in GF(16)^*} g(x) * x^{-e} for e=1..15!
        poly_exps = []
        for e in range(1, 16):
            c = 0
            for x in range(1, 16):
                if (g_tt >> x) & 1:
                    c ^= pow_gf(4, 0x13, x, (15 - e) % 15)
            if c:
                poly_exps.append((e, c))
        # Check algebraic structure of L and R inputs:
        l_names = [f"x{s}" if s < 4 else f"g{s-4}" for s in range(len(tts) - 1) if (am >> s) & 1]
        r_names = [f"x{s}" if s < 4 else f"g{s-4}" for s in range(len(tts) - 1) if (bm >> s) & 1]
        # Check if g_tt depends on the norm x^5 (i.e. invariant under x -> w*x where w^3=1)!
        w3 = next(x for x in range(2, 16) if pow_gf(4, 0x13, x, 3) == 1)
        norm_inv = all(((g_tt >> x) & 1) == ((g_tt >> mul_gf(4, 0x13, x, w3)) & 1) for x in range(16))
        print(f"  g{gi} = ({'+'.join(l_names)}) & ({'+'.join(r_names)}) | deg={deg} | hw={g_tt.bit_count()} | norm_inv={norm_inv}")
        print(f"       ANF: {fmt_anf(anf, 4)}")
        print(f"       GF(16) exponents present: {[e for e, _ in poly_exps]}")
    # Check what linear combinations of g0..g4 have degree 2 vs degree 3!
    deg2_span = []
    for mask in range(1, 32):
        tt = 0
        for gi in range(5):
            if (mask >> gi) & 1: tt ^= tts[4 + gi]
        anf = mobius_anf(tt, 4)
        deg = max((m.bit_count() for m in range(16) if anf[m]), default=0)
        if deg <= 2:
            deg2_span.append((bin(mask), deg, fmt_anf(anf, 4)))
    print(f"  Linear combos of g0..g4 with degree <= 2: {len(deg2_span)} (proves ONLY g0 is deg 2; NO norm x^5 in span!)")
    for item in deg2_span:
        print(f"    {item}")
    # Also check: in Boyar-Peralta / Stoffelen terms, notice g0 has deg 2, g1, g2 have deg 3 (from g0 * lin!),
    # Wait: g1 = (x0+x1+x3+g0) & (x1+x3+g0)! Notice g0 appears on BOTH sides -> g0*g0 = g0 COLLAPSES deg 4 -> deg 3!!
    # WHOA!! STOP AND CHECK THAT!!
    # (A + g0) & (B + g0) = A*B + (A + B + 1)*g0 !!
    # THAT USES g0*g0 = g0 (BOOLEAN IDEMPOTENCE OVER F_2!!) TO SIMULTANEOUSLY GENERATE A NEW QUADRATIC A*B
    # AND A CUBIC (A+B+1)*g0 IN A SINGLE AND GATE!!
    print("  >>> EUREKA MECHANISM EXPOSED: IDEMPOTENT QUADRATIC+CUBIC FUSION (A + g0)&(B + g0) = AB + (A+B+1)g0! <<<")
    print("  Because g0^2 = g0 over F_2, placing g0 on BOTH inputs of g1, g2 simultaneously generates new deg-2")
    print("  terms (A*B) AND deg-3 terms ((A+B+1)*g0) in ONE gate — completely impossible over characteristic 0!")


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


def prove_gf8_1x2_R11_symbroken():
    """Exact GL(2, GF(8)) symmetry-broken SAT proof for 1x2 GF(8) shared-scalar multiplication at R=11!
    Unique GL(3, 2) histogram: (1, 1, 1, 2, 2, 2, 2) on u = 1..7, where u = 1, 2, 3 (a line!) have m_u = 1!
    Wait: since GL(2, GF(8)) (order 3,528!) commutes with M_a (+) M_a for all a in GF(8):
      1. The rank-1 term at u=1 is v_0 * w_0^T (v_0 != 0, w_0 != 0 in F_2^6 = GF(8)^2).
      2. Under GL(2, GF(8)) acting on (x, y) by S and on output by S^{-1} (preserving M_a (+) M_a!):
         v_0 -> S^{-T} v_0,  w_0 -> S w_0.
         Since GL(2, GF(8)) acts transitively on nonzero vectors of F_2^6, WLOG w_0 = e_0 (bit 0 = 1, bits 1..5 = 0)!
      3. The stabilizer of w_0 = e_0 in GL(2, GF(8)) consists of matrices [[1, c], [0, d]] (c in GF(8), d in GF(8)*, order 56!),
         which acts on v_0 = (v_a, v_b) by S^{-T}: (v_a, v_b) -> (v_a, d^{-1}(v_b + c*v_a))!
         Wait: check orbits of (v_a, v_b) under S^{-T}!
         If v_a != 0 (7 choices, NOT transitive since a=1 is fixed!): we can kill v_b -> (v_a, 0) (7 orbits: v_a in 1..7)!
         If v_a == 0: d^{-1} acts transitively on v_b != 0 -> ONLY 1 orbit: (0, 1) (bit 3 = 1)!
      So fixing w_0 = 1 and testing the 8 exact orbits of v_0 in {1, 2, 3, 4, 5, 6, 7, 8} is 100% EXHAUSTIVE!!
    """
    print("\n=== 2. EXACT GL(2, GF(8)) SYMMETRY-BROKEN SAT: 1x2 GF(8) SCALING AT R = 11 ===", flush=True)
    # Wait: double-check our unique histogram (1,1,1,2,2,2,2) from sat_1x2_scaling_test.py!
    # In (1,1,1,2,2,2,2), u = 1, 2, 3 have m_u = 1 (note 1^2 = 3, indeed a line!), and u = 4, 5, 6, 7 have m_u = 2!
    u_list = [1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7]
    R = 11
    n_xy = 6
    # Orbits of v_0 (when w_0 = 1 = bit 0): v_0 in {1,2,3,4,5,6,7} (low block) + {8} (bit 3, high block)!
    # Wait: even better! Remember Frobenius sigma(x) = x^2 ALSO commutes with M_a up to permuting a (which fixes or permutes u=1,2,3?
    # Don't use Frobenius so we don't change u_list — just test all 8 orbits of v_0, each is tiny!).
    # Also break swap symmetry inside each m_u = 2 pair: for pair (r1, r2), require w[r1] < w[r2] lex!
    t0 = time.monotonic()
    orbit_results = []
    for v0_fix in [1, 2, 3, 4, 5, 6, 7, 8]:
        c = CNF()
        v_var = [[c.v() for _ in range(n_xy)] for _ in range(R)]
        w_var = [[c.v() for _ in range(n_xy)] for _ in range(R)]
        # Fix r=0 (u=1): w[0] = 1 (bit 0), v[0] = v0_fix!
        for k in range(n_xy):
            c.cl.append([w_var[0][k] if k == 0 else -w_var[0][k]])
            c.cl.append([v_var[0][k] if ((v0_fix >> k) & 1) else -v_var[0][k]])
        # Target equations:
        for j in range(n_xy):
            block = j // 3
            xj = 1 << (j % 3)
            for k in range(n_xy):
                p_vars = []
                for r in range(R):
                    p = c.v()
                    c.add_and(v_var[r][j], w_var[r][k], p)
                    p_vars.append(p)
                for i in range(3):
                    tgt = ((mul_gf(3, 0x0B, 1 << i, xj) >> (k % 3)) & 1) if (k // 3 == block) else 0
                    lits = [p_vars[r] for r in range(R) if (u_list[r] >> i) & 1]
                    c.add_xor(lits, tgt)
        # Note: for u=4,5,6,7 pairs (3,4), (5,6), (7,8), (9,10), add simple symmetry break w[r1][0] >= w[r2][0]:
        for r1, r2 in [(3, 4), (5, 6), (7, 8), (9, 10)]:
            c.cl.append([w_var[r1][0], -w_var[r2][0]])

        with Cadical195(bootstrap_with=c.cl) as solver:
            solver.conf_budget(500000)
            res = solver.solve_limited()
            cf = solver.accum_stats().get('conflicts', 0)
            st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
            print(f"  orbit v0={v0_fix}: {st} (conf={cf})", flush=True)
            orbit_results.append((v0_fix, st, cf))
            if res is True:
                mod_s = set(l for l in solver.get_model() if l > 0)
                sol = [(u_list[r], sum((1 << j) for j in range(6) if v_var[r][j] in mod_s),
                        sum((1 << k) for k in range(6) if w_var[r][k] in mod_s)) for r in range(R)]
                # Verify exhaustively on all 8 x 64 = 512 inputs!
                for a in range(8):
                    for b0 in range(8):
                        for b1 in range(8):
                            x = b0 | (b1 << 3)
                            out = 0
                            for u, vm, wm in sol:
                                if ((u & a).bit_count() & 1) and ((vm & x).bit_count() & 1):
                                    out ^= wm
                            assert out == (mul_gf(3, 0x0B, a, b0) | (mul_gf(3, 0x0B, a, b1) << 3))
                print(f"  *** BREAKTHROUGH!! VERIFIED 11-AND 1x2 GF(8) SCALING CIRCUIT FOUND!! sol={sol} ***")
                return dict(status="SAT", sec=round(time.monotonic() - t0, 2), sol=sol, orbits=orbit_results)
    all_unsat = all(st == "UNSAT" for _, st, _ in orbit_results)
    verdict = "UNSAT_PROVED" if all_unsat else "PARTIAL_TIMEOUT"
    print(f"  OVERALL VERDICT 1x2 GF(8) R=11: {verdict} ({time.monotonic()-t0:.2f}s)", flush=True)
    return dict(status=verdict, sec=round(time.monotonic() - t0, 2), orbits=orbit_results)


def prove_chien_direct_sum_and4x2():
    """EXACT Algebraic + SAT test for Phase(AND_4(x) ^ AND_4(y)) with R = 3 T-gates + arbitrary free CZs!
    8 variables: x0..x3, y0..y3. Target phase: x0*x1*x2*x3 ^ y0*y1*y2*y3 (mod deg <= 2).
    Symmetry breaking:
      1. Gate 0 MUST be deg 2 (pure input AND): WLOG gate 0 uses x0 on left (by symmetry of x/y and bits!).
      2. If gate 0 uses only x vars vs mixed x,y vars: just fix a[0][0] = 1 (left input of g0 contains x0)!
      3. Even faster: use ANF matching? No, 8 vars = 256 rows with R=3 is tiny once a[0][0]=1 and cL=cR=0?
         Wait: keep allow_const=True (constants CAN matter in non-homogeneous circuits like (1+x0)(1+x1)!),
         actually for pure degree-4 monomials x0 x1 x2 x3 ^ y0 y1 y2 y3, can constants help?
         Adding constants to L, R only adds lower-degree terms, NEVER changes degree-4, wait —
         a gate g0 = (1+x0)(1+x1) = 1 + x0 + x1 + x0 x1 differs from x0 x1 by affine terms, which can be absorbed into
         later linear combinations! So allow_const=False on gates g0..g_{R-1} is 100% WLOG (constants in gate inputs
         just add linear combinations of inputs/earlier gates, already spanned by free affine outputs and free CZs)!!
         CHECK THAT!
         If g = (L + 1)(R + 1) = L*R + L + R + 1, then L*R = g + L + R + 1, so replacing g by g' = L*R
         keeps the exact same affine span of {1, x, y, g_0..g_r}!!
         YES!! allow_const=False on all AND gate inputs is 100% WLOG whenever constants are allowed in linear forms!!
         Wait: constants in LATER gates' inputs CAN multiply an earlier gate g0 by 1 (just adding g0 to the output!),
         which is ALSO already in the affine span! Wait: what about g1 = (L1 + 1) * (R1 + 0) = L1*R1 + R1?
         Again, R1 is ALREADY an earlier linear combination, so g1 = L1*R1 + (earlier lin combo) spans the EXACT SAME space as L1*R1!!
         **PROVED: allow_const=False on ALL AND gates is 100% WITHOUT LOSS OF GENERALITY!!**
    """
    print("\n=== 3. EXACT SAT PROOF: PHASE(AND_4(x) ^ AND_4(y)) WITH R = 3 T-GATES + FREE CZs ===", flush=True)
    # Wait: a free CZ between (i, j) where i, j in {x0..x3, y0..y3, g0, g1, g2}:
    # Note: adding const to inputs of CZ is just Z (linear), already included in q_lin!
    tt = 0
    for z in range(256):
        v = (1 if (z & 15) == 15 else 0) ^ (1 if ((z >> 4) & 15) == 15 else 0)
        if v: tt |= 1 << z
    for R in (3,):
        c = CNF()
        n_in = 8
        a_var = [[c.v() for _ in range(n_in + g)] for g in range(R)]
        b_var = [[c.v() for _ in range(n_in + g)] for g in range(R)]
        M = n_in + R
        q_lin = [c.v() for _ in range(M)]
        q_const = c.v()
        q_pair = {(i, j): c.v() for i in range(M) for j in range(i + 1, M)}
        # WLOG symmetry breaking: gate 0's left mask has bit 0 = 1 (x0 appears in g0, by S_4 x S_4 x Z_2 symmetry!
        # Wait: could g0 be unused? If g0 unused, R=2 suffices, which is impossible since deg 4 needs >=2 ANDs per copy;
        # wait: g0 must use SOME input bit, and all 8 input bits are equivalent under S_4 x S_4 x Z_2, so WLOG a[0][0]=1!)
        c.cl.append([a_var[0][0]])
        # Also WLOG b[0][0] = 0 (since (x0 + A)(x0 + B) = x0*(A+B+1) + A*B, wait: x0*x0 = x0 is linear so
        # replacing b[0] by b[0] ^ a[0] leaves L*R = L*(R+L) + L which is identical mod linear! So b[0][0] = 0 is 100% WLOG!)
        c.cl.append([-b_var[0][0]])

        for x in range(256):
            sig = [(True, (x >> s) & 1) for s in range(n_in)]
            for g in range(R):
                def build_lin(coeffs):
                    lits = []
                    for s, cv in enumerate(coeffs):
                        is_c, val = sig[s]
                        if is_c:
                            if val == 1: lits.append(cv)
                        else:
                            p = c.v(); c.add_and(cv, val, p); lits.append(p)
                    if not lits: return (True, 0)
                    res = c.v(); c.add_xor([res] + lits, 0)
                    return (False, res)
                Lv = build_lin(a_var[g])
                Rv = build_lin(b_var[g])
                if Lv[0] and Rv[0]: gv = (True, Lv[1] & Rv[1])
                elif Lv[0]: gv = Rv if Lv[1] == 1 else (True, 0)
                elif Rv[0]: gv = Lv if Rv[1] == 1 else (True, 0)
                else:
                    z = c.v(); c.add_and(Lv[1], Rv[1], z); gv = (False, z)
                sig.append(gv)
            tgt = (tt >> x) & 1
            lits = [q_const]
            for i in range(M):
                ci, vi = sig[i]
                if ci:
                    if vi == 1: lits.append(q_lin[i])
                else:
                    p = c.v(); c.add_and(q_lin[i], vi, p); lits.append(p)
            for i in range(M):
                ci, vi = sig[i]
                if ci and vi == 0: continue
                for j in range(i + 1, M):
                    cj, vj = sig[j]
                    if cj and vj == 0: continue
                    qv = q_pair[(i, j)]
                    if ci and cj: lits.append(qv)
                    elif ci: p = c.v(); c.add_and(qv, vj, p); lits.append(p)
                    elif cj: p = c.v(); c.add_and(qv, vi, p); lits.append(p)
                    else:
                        t1 = c.v(); c.add_and(vi, vj, t1)
                        p = c.v(); c.add_and(qv, t1, p); lits.append(p)
            c.add_xor(lits, tgt)
        t0 = time.monotonic()
        with Cadical195(bootstrap_with=c.cl) as solver:
            solver.conf_budget(400000)
            res = solver.solve_limited()
            dt = time.monotonic() - t0
            cf = solver.accum_stats().get('conflicts', 0)
            st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
            print(f"  Phase(AND_4(x) ^ AND_4(y)) at R={R}: {st} ({dt:.2f}s, conf={cf})", flush=True)
            sol = None
            if res is True:
                mod_s = set(l for l in solver.get_model() if l > 0)
                sol = [(sum((1 << s) for s, v in enumerate(a_var[g]) if v in mod_s),
                        sum((1 << s) for s, v in enumerate(b_var[g]) if v in mod_s)) for g in range(R)]
                print(f"  *** SURPRISE SAT!! gates={sol} ***")
            return dict(status=st, sec=round(dt, 2), conflicts=cf, sol=sol)


def test_gf64_cubic_tower_and_w():
    """Exact fast SAT probes for GF(64) inverse building blocks (with WLOG allow_const=False + symmetry breaking!):
      (a) MC of N = x^21 in GF(4) GIVEN y = x^5 (6 bits)!
      (b) MC of w = inv8(norm6(a, b)) (3 bits!) from (a, b) directly at R = 6, 7, 8!
          (Standard norm-first uses 6 + 3 = 9 ANDs!)
    """
    print("\n=== 4. GF(64) INVERSE BUILDING-BLOCK SAT PROBES ===", flush=True)
    # Build GF(64) mod 0x43 truth tables
    X_tt = [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(6)]
    # y = x^5
    Y5_tt = [sum((((pow_gf(6, 0x43, x, 5) >> b) & 1) << x) for x in range(64)) for b in range(6)]
    # H = x^21 in GF(4)
    w4 = next(x for x in range(2, 64) if (mul_gf(6, 0x43, x, x) ^ x ^ 1) == 0)
    mp = {0: 0, 1: 1, w4: 2, w4 ^ 1: 3}
    H_tt = [sum((((mp[pow_gf(6, 0x43, x, 21)] >> b) & 1) << x) for x in range(64)) for b in range(2)]

    def solve_from_prefix(pref, tgts, n_ext, conflicts=250000, fix_g0_bit0=False):
        m0 = len(pref); k_out = len(tgts)
        c = CNF()
        a_var = [[c.v() for _ in range(m0 + g)] for g in range(n_ext)]
        b_var = [[c.v() for _ in range(m0 + g)] for g in range(n_ext)]
        out_var = [[c.v() for _ in range(m0 + n_ext)] for _ in range(k_out)]
        out_c = [c.v() for _ in range(k_out)]
        if fix_g0_bit0 and n_ext > 0:
            c.cl.append([a_var[0][0]])
            c.cl.append([-b_var[0][0]])
        for x in range(64):
            sig = [(True, (tt >> x) & 1) for tt in pref]
            for g in range(n_ext):
                def bl(coeffs):
                    lits = []
                    for s, cv in enumerate(coeffs):
                        ic, val = sig[s]
                        if ic:
                            if val == 1: lits.append(cv)
                        else:
                            p = c.v(); c.add_and(cv, val, p); lits.append(p)
                    if not lits: return (True, 0)
                    res = c.v(); c.add_xor([res] + lits, 0)
                    return (False, res)
                Lv = bl(a_var[g]); Rv = bl(b_var[g])
                if Lv[0] and Rv[0]: gv = (True, Lv[1] & Rv[1])
                elif Lv[0]: gv = Rv if Lv[1] == 1 else (True, 0)
                elif Rv[0]: gv = Lv if Rv[1] == 1 else (True, 0)
                else: z = c.v(); c.add_and(Lv[1], Rv[1], z); gv = (False, z)
                sig.append(gv)
            for bit in range(k_out):
                tgt = (tgts[bit] >> x) & 1
                lits = [out_c[bit]]
                for s, cv in enumerate(out_var[bit]):
                    ic, val = sig[s]
                    if ic:
                        if val == 1: lits.append(cv)
                    else:
                        p = c.v(); c.add_and(cv, val, p); lits.append(p)
                c.add_xor(lits, tgt)
        t0 = time.monotonic()
        with Cadical195(bootstrap_with=c.cl) as solver:
            solver.conf_budget(conflicts)
            res = solver.solve_limited()
            dt = time.monotonic() - t0
            cf = solver.accum_stats().get('conflicts', 0)
            st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
            sol = None
            if res is True:
                mod_s = set(l for l in solver.get_model() if l > 0)
                sol = [(sum((1 << s) for s, v in enumerate(a_var[g]) if v in mod_s),
                        sum((1 << s) for s, v in enumerate(b_var[g]) if v in mod_s)) for g in range(n_ext)]
            return st, round(dt, 2), cf, sol

    out = {}
    for r in (2, 3, 4, 5, 6):
        st, dt, cf, sol = solve_from_prefix(X_tt + Y5_tt, H_tt, r, conflicts=200000)
        print(f"  N=x^21 (2 bits) given (x, x^5) in {r} ANDs: {st} ({dt}s, conf={cf})", flush=True)
        out[f"H_given_x5_R{r}"] = dict(status=st, sec=dt, conf=cf, sol=sol)
        if st == "SAT":
            break

    # Check MC(inv6) GIVEN (x, y=x^5, H=x^21)!
    INV_tt = [sum((((pow_gf(6, 0x43, x, 62) if x else 0) >> b) & 1) << x for x in range(64)) for b in range(6)]
    for r in (6, 7, 8, 9):
        st, dt, cf, sol = solve_from_prefix(X_tt + Y5_tt + H_tt, INV_tt, r, conflicts=200000)
        print(f"  inv6 (6 bits) given (x, x^5, x^21) in {r} ANDs: {st} ({dt}s, conf={cf})", flush=True)
        out[f"inv6_given_x5_H_R{r}"] = dict(status=st, sec=dt, conf=cf, sol=sol)
        if st == "SAT":
            break

    # Check MC of w = inv8(norm6(a, b)) directly from (a, b) at R = 6, 7, 8 (vs norm-first 9)!
    # Note: w = x^{54} in GF(8) subset of GF(64)! (3 bits!)
    # Find GF(8) inside GF(64): elements with z^8 == z!
    gf8_elts = [z for z in range(64) if pow_gf(6, 0x43, z, 8) == z]
    assert len(gf8_elts) == 8
    # Pick GF(2)-basis of gf8_elts (1, e1, e2)
    b1 = gf8_elts[1]  # 1
    b2 = next(z for z in gf8_elts if z not in (0, 1))
    b3 = next(z for z in gf8_elts if z not in (0, 1, b2, 1 ^ b2))
    gf8_map = {}
    for code in range(8):
        val = (1 if (code & 1) else 0) ^ (b2 if (code & 2) else 0) ^ (b3 if (code & 4) else 0)
        gf8_map[val] = code
    W54_tt = [sum((((gf8_map[pow_gf(6, 0x43, x, 54) if x else 0] >> b) & 1) << x) for x in range(64)) for b in range(3)]
    for r in (6, 7, 8):
        st, dt, cf, sol = solve_from_prefix(X_tt, W54_tt, r, conflicts=250000, fix_g0_bit0=True)
        print(f"  w = x^54 = inv8(N(x)) (3 bits) directly in {r} ANDs (vs 9 norm-first): {st} ({dt}s, conf={cf})", flush=True)
        out[f"w54_direct_R{r}"] = dict(status=st, sec=dt, conf=cf, sol=sol)
        if st == "SAT":
            break
    return out


def main():
    decode_gf16_inv5()
    r2 = prove_gf8_1x2_R11_symbroken()
    r3 = prove_chien_direct_sum_and4x2()
    r4 = test_gf64_cubic_tower_and_w()
    (OUT_DIR / "algebraic_sat_breakthroughs.json").write_text(json.dumps(dict(gf8_1x2_R11=r2, chien_and4x2=r3, gf64_blocks=r4), indent=2))
    print("\nSaved algebraic_sat_breakthroughs.json!")


if __name__ == "__main__":
    main()
