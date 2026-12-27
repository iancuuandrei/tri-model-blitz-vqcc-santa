"""Exact SAT (CaDiCaL 1.9.5) Investigation of Non-Bilinear & 1-Sided Polarized Multiplication
and GF(64) Inverse Barriers for Google Quantum VQCC Task 2 (DQI).

Tests FOUR completely unprobed mathematical breakthroughs:
  1. 1-Sided Polarized Multiplication (Q_y(y) == 0 identically, arbitrary Q_x(x)!):
     - GF(8):  R_bil = 6 -> Test R = 5 (if SAT, lifts to 35*K + setup for 1xK batches in GF(2^12)!)
     - GF(16): R_bil = 9 -> Test R = 7, 8 (if R=7 SAT, lifts to 35*K; if R=8 SAT, lifts to 40*K!)
     - Wronskian (xy, xy^2) over GF(8) (R_bil=7) and GF(16) (R_bil>=12) with Q_y == 0!
  2. Unrestricted Arbitrary-Depth Non-Bilinear Boolean Multiplicative Complexity C_AND:
     - GF(8) multiplication: Can ANY depth XOR-AND circuit compute xy in 5 ANDs? (beats bilinear 6!)
     - Wronskian (xy, xy^2) over GF(4): Can ANY depth circuit do it in 3 ANDs? (beats bilinear 4!)
     - Wronskian (xy, xy^2) over GF(8): Can ANY depth circuit do it in 6 ANDs? (beats bilinear 7!)
  3. Exact Bilinear & Polarized Rank of Wronskian (xy, xy^2) over GF(16) (R = 11, 12, 13; R_pol = 9, 10).
  4. Exact Multiplicative Complexity of ALL power maps x^k in GF(64) (x^3, x^5, x^7, x^9, x^11, x^21)
     and Frobenius-structured / interleaved non-tower GF(64) inverse <= 15 ANDs!

Run with WSL .venv Python (pysat + CaDiCaL195).
"""
import json
import time
from pysat.solvers import Solver


def mul_poly(a, b, mod, deg):
    r = 0
    for i in range(deg):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (r >> i) & 1:
            r ^= mod << (i - deg)
    return r


class SatHelper:
    def __init__(self, name="cadical195"):
        self.s = Solver(name=name)
        self.nv = 0

    def var(self):
        self.nv += 1
        return self.nv

    def vars(self, n):
        return [self.var() for _ in range(n)]

    def add_and(self, a, b):
        """Return z = a AND b."""
        z = self.var()
        self.s.add_clause([-z, a])
        self.s.add_clause([-z, b])
        self.s.add_clause([z, -a, -b])
        return z

    def add_xor2(self, a, b):
        """Return z = a XOR b."""
        z = self.var()
        self.s.add_clause([-a, -b, -z])
        self.s.add_clause([-a, b, z])
        self.s.add_clause([a, -b, z])
        self.s.add_clause([a, b, -z])
        return z

    def add_xor_list(self, lits, rhs=0):
        """Enforce XOR(lits) == rhs."""
        if not lits:
            if rhs:
                self.s.add_clause([])
            return
        if len(lits) == 1:
            self.s.add_clause([lits[0] if rhs else -lits[0]])
            return
        cur = lits[0]
        for x in lits[1:-1]:
            cur = self.add_xor2(cur, x)
        last = lits[-1]
        if rhs == 0:
            # cur == last
            self.s.add_clause([-cur, last])
            self.s.add_clause([cur, -last])
        else:
            # cur != last
            self.s.add_clause([-cur, -last])
            self.s.add_clause([cur, last])

    def solve(self, conflict_budget=None):
        if conflict_budget is not None:
            self.s.conf_budget(conflict_budget)
            res = self.s.solve_limited()
        else:
            res = self.s.solve()
        st = self.s.accum_stats()
        model = self.s.get_model() if res is True else None
        return res, model, st

    def close(self):
        self.s.delete()


def val_of(model, v):
    return 1 if model[v - 1] > 0 else 0


# ==============================================================================
# TEST 1: 1-SIDED POLARIZED MULTIPLICATION (Q_y(y) == 0 IDENTICALLY!)
# ==============================================================================
def test_one_sided_polarized(name, n_in, n_out, target_fn, R, kill_y=True, kill_x=False, budget=500000):
    """Find R mixed gates P_r = (a_r.x + b_r.y)(c_r.x + d_r.y) with output weights w_r in F_2^{n_out}
    such that:
      - Cross bilinear tensor sum_r w_r (a_r d_r^T + c_r b_r^T) == target_fn
      - If kill_y: pure-y alternating tensor sum_r w_r (b_r d_r^T + d_r b_r^T) == 0 identically!
      - If kill_x: pure-x alternating tensor sum_r w_r (a_r c_r^T + c_r a_r^T) == 0 identically!
    """
    t0 = time.time()
    sh = SatHelper()
    a = [sh.vars(n_in) for _ in range(R)]
    b = [sh.vars(n_in) for _ in range(R)]
    c = [sh.vars(n_in) for _ in range(R)]
    d = [sh.vars(n_in) for _ in range(R)]
    w = [sh.vars(n_out) for _ in range(R)]

    # Precompute target basis products target[i][j] (n_out bits)
    T = [[target_fn(1 << i, 1 << j) for j in range(n_in)] for i in range(n_in)]

    # Cross equations: for all (i, j) in [n_in]^2 and o in [n_out]:
    #   XOR_r w[r][o] & ((a[r][i] & d[r][j]) ^ (c[r][i] & b[r][j])) == (T[i][j] >> o) & 1
    for i in range(n_in):
        for j in range(n_in):
            cross_r = []
            for r in range(R):
                t1 = sh.add_and(a[r][i], d[r][j])
                t2 = sh.add_and(c[r][i], b[r][j])
                cross_r.append(sh.add_xor2(t1, t2))
            for o in range(n_out):
                terms = [sh.add_and(w[r][o], cross_r[r]) for r in range(R)]
                sh.add_xor_list(terms, (T[i][j] >> o) & 1)

    if kill_y:
        # Pure-y alternating tensor == 0: for all 0 <= i < j < n_in and o in [n_out]:
        #   XOR_r w[r][o] & ((b[r][i] & d[r][j]) ^ (b[r][j] & d[r][i])) == 0
        for i in range(n_in):
            for j in range(i + 1, n_in):
                py_r = []
                for r in range(R):
                    t1 = sh.add_and(b[r][i], d[r][j])
                    t2 = sh.add_and(b[r][j], d[r][i])
                    py_r.append(sh.add_xor2(t1, t2))
                for o in range(n_out):
                    terms = [sh.add_and(w[r][o], py_r[r]) for r in range(R)]
                    sh.add_xor_list(terms, 0)

    if kill_x:
        for i in range(n_in):
            for j in range(i + 1, n_in):
                px_r = []
                for r in range(R):
                    t1 = sh.add_and(a[r][i], c[r][j])
                    t2 = sh.add_and(a[r][j], c[r][i])
                    px_r.append(sh.add_xor2(t1, t2))
                for o in range(n_out):
                    terms = [sh.add_and(w[r][o], px_r[r]) for r in range(R)]
                    sh.add_xor_list(terms, 0)

    # Symmetry breaking: w[0] != 0
    sh.s.add_clause(w[0])
    res, model, st = sh.solve(budget)
    dt = time.time() - t0
    witness = None
    if res is True:
        witness = []
        for r in range(R):
            av = sum(val_of(model, a[r][i]) << i for i in range(n_in))
            bv = sum(val_of(model, b[r][i]) << i for i in range(n_in))
            cv = sum(val_of(model, c[r][i]) << i for i in range(n_in))
            dv = sum(val_of(model, d[r][i]) << i for i in range(n_in))
            wv = sum(val_of(model, w[r][o]) << o for o in range(n_out))
            witness.append((av, bv, cv, dv, wv))
        # Exhaustively verify ALL (x, y) pairs!!
        Qx = [0] * (1 << n_in)
        Qy = [0] * (1 << n_in)
        for x in range(1 << n_in):
            v = 0
            for av, bv, cv, dv, wv in witness:
                if ((av & x).bit_count() & 1) and ((cv & x).bit_count() & 1):
                    v ^= wv
            Qx[x] = v
        for y in range(1 << n_in):
            v = 0
            for av, bv, cv, dv, wv in witness:
                if ((bv & y).bit_count() & 1) and ((dv & y).bit_count() & 1):
                    v ^= wv
            Qy[y] = v
        # Check Qy is LINEAR if kill_y!
        if kill_y:
            for y in range(1 << n_in):
                lin_y = 0
                for i in range(n_in):
                    if (y >> i) & 1:
                        lin_y ^= Qy[1 << i]
                assert Qy[y] == lin_y, "Qy not linear!"
        if kill_x:
            for x in range(1 << n_in):
                lin_x = 0
                for i in range(n_in):
                    if (x >> i) & 1:
                        lin_x ^= Qx[1 << i]
                assert Qx[x] == lin_x, "Qx not linear!"
        for x in range(1 << n_in):
            for y in range(1 << n_in):
                got = Qx[x] ^ Qy[y]
                for av, bv, cv, dv, wv in witness:
                    l1 = ((av & x).bit_count() ^ (bv & y).bit_count()) & 1
                    l2 = ((cv & x).bit_count() ^ (dv & y).bit_count()) & 1
                    if l1 and l2:
                        got ^= wv
                assert got == target_fn(x, y), f"Mismatch at {x},{y}"
    sh.close()
    status = "SAT (VERIFIED!)" if res is True else ("UNSAT (PROVED!)" if res is False else "TIMEOUT")
    print(f"  [1-sided pol] {name:24s} R={R:2d} kill_y={int(kill_y)} kill_x={int(kill_x)} -> {status:16s} "
          f"({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
    if witness:
        print(f"     WITNESS: {witness}", flush=True)
    return status, witness


# ==============================================================================
# TEST 2: UNRESTRICTED ARBITRARY-DEPTH NON-BILINEAR BOOLEAN CIRCUIT (MC)
# ==============================================================================
def test_arbitrary_depth_mc(name, n_bits, n_out, truth_table, R, budget=500000):
    """Exact SAT encoding of ANY XOR-AND circuit with R AND gates on n_bits inputs computing n_out outputs.
    Inputs: x_0, ..., x_{n_bits-1}. Constant 1 allowed.
    Gate g (0 <= g < R):
      L_g = c_{L,g} ^ XOR_{i<n} a_{g,i} x_i ^ XOR_{j<g} p_{g,j} t_j
      R_g = c_{R,g} ^ XOR_{i<n} b_{g,i} x_i ^ XOR_{j<g} q_{g,j} t_j
      t_g = L_g & R_g
    Outputs (0 <= o < n_out):
      y_o = c_{O,o} ^ XOR_{i<n} u_{o,i} x_i ^ XOR_{g<R} w_{o,g} t_g
    Evaluated over ALL 2^{n_bits} inputs! (Feasible for n_bits <= 6, i.e. 64 inputs -> GF(4), GF(8), GF(64)!)
    """
    t0 = time.time()
    sh = SatHelper()
    N = 1 << n_bits

    # Circuit parameters
    cL = sh.vars(R)
    cR = sh.vars(R)
    a = [sh.vars(n_bits) for _ in range(R)]
    b = [sh.vars(n_bits) for _ in range(R)]
    p = [sh.vars(g) for g in range(R)]
    q = [sh.vars(g) for g in range(R)]
    cO = sh.vars(n_out)
    u = [sh.vars(n_bits) for _ in range(n_out)]
    w = [sh.vars(R) for _ in range(n_out)]

    # If truth_table[0] == 0 for all outputs, we can still allow affine constants in L_g, R_g
    # (Wait: in GF(2), (x + 1)(y + 1) = xy + x + y + 1, so constants in L_g, R_g only change linear part
    # when inputs are primary, EXCEPT at depth >= 2 where (1 + t_j) is NOT linear! So keep cL, cR!)

    # Evaluate on all N inputs
    for inp in range(N):
        t_vals = []
        for g in range(R):
            l_terms = [cL[g]] + [a[g][i] for i in range(n_bits) if (inp >> i) & 1]
            for j in range(g):
                l_terms.append(sh.add_and(p[g][j], t_vals[j]))
            Lg = sh.var()
            sh.add_xor_list(l_terms + [Lg], 0)

            r_terms = [cR[g]] + [b[g][i] for i in range(n_bits) if (inp >> i) & 1]
            for j in range(g):
                r_terms.append(sh.add_and(q[g][j], t_vals[j]))
            Rg = sh.var()
            sh.add_xor_list(r_terms + [Rg], 0)

            t_vals.append(sh.add_and(Lg, Rg))

        target = truth_table[inp]
        for o in range(n_out):
            o_terms = [cO[o]] + [u[o][i] for i in range(n_bits) if (inp >> i) & 1]
            for g in range(R):
                o_terms.append(sh.add_and(w[o][g], t_vals[g]))
            sh.add_xor_list(o_terms, (target >> o) & 1)

    res, model, st = sh.solve(budget)
    dt = time.time() - t0
    circ = None
    if res is True:
        circ = {
            "gates": [
                (
                    val_of(model, cL[g]),
                    sum(val_of(model, a[g][i]) << i for i in range(n_bits)),
                    sum(val_of(model, p[g][j]) << j for j in range(g)),
                    val_of(model, cR[g]),
                    sum(val_of(model, b[g][i]) << i for i in range(n_bits)),
                    sum(val_of(model, q[g][j]) << j for j in range(g)),
                )
                for g in range(R)
            ],
            "outs": [
                (
                    val_of(model, cO[o]),
                    sum(val_of(model, u[o][i]) << i for i in range(n_bits)),
                    sum(val_of(model, w[o][g]) << g for g in range(R)),
                )
                for o in range(n_out)
            ],
        }
        # Independently verify ALL N inputs!
        for inp in range(N):
            tv = 0
            for g, (cl, am, pm, cr, bm, qm) in enumerate(circ["gates"]):
                lv = cl ^ ((am & inp).bit_count() & 1) ^ ((pm & tv).bit_count() & 1)
                rv = cr ^ ((bm & inp).bit_count() & 1) ^ ((qm & tv).bit_count() & 1)
                if lv & rv:
                    tv |= 1 << g
            outv = 0
            for o, (co, um, wm) in enumerate(circ["outs"]):
                ov = co ^ ((um & inp).bit_count() & 1) ^ ((wm & tv).bit_count() & 1)
                if ov:
                    outv |= 1 << o
            assert outv == truth_table[inp], f"Circuit verify failed at inp={inp}"
    sh.close()
    status = "SAT (VERIFIED!)" if res is True else ("UNSAT (PROVED!)" if res is False else "TIMEOUT")
    print(f"  [Unrestricted MC] {name:24s} R={R:2d} -> {status:16s} ({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
    if circ:
        print(f"     CIRCUIT: {circ}", flush=True)
    return status, circ


def main():
    results = {}
    mul4 = lambda x, y: mul_poly(x, y, 0x7, 2)
    mul8 = lambda x, y: mul_poly(x, y, 0xB, 3)
    mul16 = lambda x, y: mul_poly(x, y, 0x13, 4)
    mul64 = lambda x, y: mul_poly(x, y, 0x43, 6)
    wr4 = lambda x, y: mul4(x, y) | (mul4(x, mul4(y, y)) << 2)
    wr8 = lambda x, y: mul8(x, y) | (mul8(x, mul8(y, y)) << 3)
    wr16 = lambda x, y: mul16(x, y) | (mul16(x, mul16(y, y)) << 4)

    print("=== PART 1: 1-SIDED POLARIZED MULTIPLICATION (Q_y == 0) ===", flush=True)
    # 1a. GF(8) mul (bil=6): can R=5 work with Q_y==0?
    results["1pol_gf8_R5"] = test_one_sided_polarized("GF(8) mul", 3, 3, mul8, 5, kill_y=True, budget=500000)[0]
    # 1b. GF(16) mul (bil=9): can R=8 or R=7 work with Q_y==0?
    results["1pol_gf16_R8"] = test_one_sided_polarized("GF(16) mul", 4, 4, mul16, 8, kill_y=True, budget=400000)[0]
    results["1pol_gf16_R7"] = test_one_sided_polarized("GF(16) mul", 4, 4, mul16, 7, kill_y=True, budget=400000)[0]
    # 1c. Wronskian GF(16) (bil>=12, pol=10): test bilinear R=12, 13 AND 1-sided pol R=10, 11!
    results["1pol_wr16_R10"] = test_one_sided_polarized("Wronskian GF(16)", 4, 8, wr16, 10, kill_y=True, budget=300000)[0]
    results["1pol_wr16_R11"] = test_one_sided_polarized("Wronskian GF(16)", 4, 8, wr16, 11, kill_y=True, budget=300000)[0]
    results["bil_wr16_R12"] = test_one_sided_polarized("Wronskian GF(16) bil", 4, 8, wr16, 12, kill_y=True, kill_x=True, budget=300000)[0]
    results["bil_wr16_R13"] = test_one_sided_polarized("Wronskian GF(16) bil", 4, 8, wr16, 13, kill_y=True, kill_x=True, budget=300000)[0]

    print("\n=== PART 2: UNRESTRICTED ARBITRARY-DEPTH NON-BILINEAR MC ===", flush=True)
    # 2a. Wronskian GF(4) (4 inputs -> 4 outputs, bil=4): test R=3!
    tt_wr4 = [wr4(i & 3, i >> 2) for i in range(16)]
    results["mc_wr4_R3"] = test_arbitrary_depth_mc("Wronskian GF(4)", 4, 4, tt_wr4, 3, budget=500000)[0]
    # 2b. GF(8) mul (6 inputs -> 3 outputs, bil=6): test R=5!
    tt_mul8 = [mul8(i & 7, i >> 3) for i in range(64)]
    results["mc_mul8_R5"] = test_arbitrary_depth_mc("GF(8) mul (ANY depth!)", 6, 3, tt_mul8, 5, budget=600000)[0]
    # 2c. Wronskian GF(8) (6 inputs -> 6 outputs, bil=7): test R=6!
    tt_wr8 = [wr8(i & 7, i >> 3) for i in range(64)]
    results["mc_wr8_R6"] = test_arbitrary_depth_mc("Wronskian GF(8) ANY", 6, 6, tt_wr8, 6, budget=400000)[0]

    print("\n=== PART 3: EXACT MC OF POWER MAPS IN GF(64) (6 bits -> 6 bits) ===", flush=True)
    def pow64(x, e):
        r = 1
        while e:
            if e & 1:
                r = mul64(r, x)
            x = mul64(x, x)
            e >>= 1
        return r
    for e, r_try in [(3, 5), (3, 6), (3, 7), (5, 7), (7, 8), (7, 9), (9, 6), (9, 7), (21, 6), (21, 7)]:
        tt = [pow64(x, e) if x else 0 for x in range(64)]
        out_bits = 2 if e == 21 else 6
        if e == 21:
            # Map image (4 values in GF(4) < GF(64)) to 2 bits!
            vals = sorted(set(tt))
            mp = {v: idx for idx, v in enumerate(vals)}
            tt = [mp[v] for v in tt]
        results[f"pow64_x{e}_R{r_try}"] = test_arbitrary_depth_mc(f"GF(64) x^{e}", 6, out_bits, tt, r_try, budget=150000)[0]

    with open("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_sub275b_alggeom/sat_nonbilinear_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nALL DONE! Saved sat_nonbilinear_results.json", flush=True)


if __name__ == "__main__":
    main()
