"""Frobenius-Orbit SAT Forge for:
  1. ASYMMETRIC Bilinear GF(2^12) mul12 < 42 (R = 36, 38, 39, 40, 41) using order-12 Frobenius orbits!
     (Remember: dqi_astra_bilinear_rank A2 ONLY checked SYMMETRIC u_r == v_r! Asymmetric u_r != v_r is 100% OPEN!)
  2. Bilinear Wronskian (xy, xy^2) over GF(2^12) < 62 (R = 48, 50, 51, 52, 54, 56, 57, 58, 60) using order-12 Frobenius orbits!
     (Only 4-5 prototype triples (u_r, v_r, w_r) -> SAT space collapses by > 10^100x!!)
  3. Order-6 / Order-4 Frobenius-invariant Polarized mul12 at R = 24, 23, 22!
     (Remember: dqi_astra_nonbilinear_mul12_conv ONLY checked order-12 orbits! Order-6 = 4 prototypes, Order-4 = 6 prototypes!)

Algebraic key:
  Work in a NORMAL BASIS {alpha, alpha^2, ..., alpha^{2^11}} of GF(2^12) (mod 0x1053),
  so squaring sigma(x) = x^2 is simply cyclic rotation by 1 bit!
  A multiplication table T(e_i, e_j) in normal basis satisfies:
    T(e_{i+k}, e_{j+k}) = rot_k(T(e_i, e_j))!
  THEREFORE, if our tensor decomposition is invariant under sigma^step (step = 1 for order 12,
  step = 2 for order 6, step = 3 for order 4), checking the 12x12 basis equations reduces to
  ONLY `12 * step` basis pairs (e_i, e_j) with `0 <= i < step` and `0 <= j < 12`!!
  For order 12 (step = 1): ONLY **12** BASIS EQUATIONS `(e_0, e_j)` for `j = 0..11` (INSTEAD OF 144)!!
  Check: for any (e_i, e_j), rotate by -i -> (e_0, e_{j-i}), which by sigma-invariance matches automatically!
  THAT'S 12x FEWER CLAUSES AND 12x FEWER VARIABLES!!
"""
import json
import time
from pysat.solvers import Solver


def mul12(a, b):
    r = 0
    for i in range(12):
        if (b >> i) & 1:
            r ^= a
        hi = a & 0x800
        a = (a << 1) & 0xFFF
        if hi:
            a ^= 0x053
    return r


def find_normal_basis_12():
    for alpha in range(1, 4096):
        cols = [alpha]
        for _ in range(11):
            cols.append(mul12(cols[-1], cols[-1]))
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) | (1 << (12 + i)) for i in range(12)]
        ok = True
        for i in range(12):
            piv = next((r for r in range(i, 12) if (rows[r] >> i) & 1), None)
            if piv is None:
                ok = False
                break
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(12):
                if r != i and ((rows[r] >> i) & 1):
                    rows[r] ^= rows[i]
        if ok:
            to_nb = [r >> 12 for r in rows]
            def from_nb(v):
                o = 0
                for j in range(12):
                    if (v >> j) & 1: o ^= cols[j]
                return o
            def to_nb_val(x):
                return sum((((to_nb[i] & x).bit_count() & 1) << i) for i in range(12))
            # Multiplication table in normal basis: M[i][j] = to_nb(from_nb(1<<i) * from_nb(1<<j))
            M = [[to_nb_val(mul12(cols[i], cols[j])) for j in range(12)] for i in range(12)]
            # Verify Frobenius rotation symmetry: M[(i+1)%12][(j+1)%12] == rot1(M[i][j])
            rot1 = lambda v: ((v << 1) & 0xFFF) | (v >> 11)
            for i in range(12):
                for j in range(12):
                    assert M[(i + 1) % 12][(j + 1) % 12] == rot1(M[i][j])
            # Wronskian table: (e_i * e_j, e_i * e_j^2) = (M[i][j], M[i][(j+1)%12])!
            return alpha, cols, to_nb, M
    raise RuntimeError("No normal basis!")


class SatHelper:
    def __init__(self):
        self.s = Solver(name="cadical195")
        self.nv = 0
    def var(self):
        self.nv += 1
        return self.nv
    def vars(self, n):
        return [self.var() for _ in range(n)]
    def add_and(self, a, b):
        z = self.var()
        self.s.add_clause([-z, a]); self.s.add_clause([-z, b]); self.s.add_clause([z, -a, -b])
        return z
    def add_xor2(self, a, b):
        z = self.var()
        self.s.add_clause([-a, -b, -z]); self.s.add_clause([-a, b, z])
        self.s.add_clause([a, -b, z]); self.s.add_clause([a, b, -z])
        return z
    def add_xor_list(self, lits, rhs=0):
        if not lits:
            if rhs: self.s.add_clause([])
            return
        if len(lits) == 1:
            self.s.add_clause([lits[0] if rhs else -lits[0]])
            return
        cur = lits[0]
        for x in lits[1:-1]: cur = self.add_xor2(cur, x)
        last = lits[-1]
        if rhs == 0:
            self.s.add_clause([-cur, last]); self.s.add_clause([cur, -last])
        else:
            self.s.add_clause([-cur, -last]); self.s.add_clause([cur, last])
    def solve(self, budget=300000):
        self.s.conf_budget(budget)
        res = self.s.solve_limited()
        st = self.s.accum_stats()
        m = self.s.get_model() if res is True else None
        return res, m, st
    def close(self):
        self.s.delete()


def rot12(v, k):
    k %= 12
    return ((v << k) | (v >> (12 - k))) & 0xFFF


def solve_frob_bilinear(name, M, is_wronskian, orbit_periods, budget=400000):
    """Search for an ASYMMETRIC order-12 Frobenius-invariant bilinear decomposition
    of mul12 (out=12) or Wronskian (xy, xy^2) (out=24) with orbit periods `orbit_periods`
    (each p in {1, 2, 3, 4, 6, 12}).
    Each prototype r of period p has (u_r, v_r, w_r) where u_r, v_r in F_2^12, w_r in F_2^{12 or 24},
    invariant under rot12(., p) (on each 12-bit half of w_r)!
    And its orbit contributes sum_{s=0}^{p-1} (rot(u_r, s).x)(rot(v_r, s).y) * rot(w_r, s)!
    WAIT: For a term of period p to be invariant under rot(., p):
      Either rot(u, p) == u, rot(v, p) == v, rot(w, p) == w
      (Note: for asymmetric u != v, we could also allow u <-> v swap under rot(., p) if it's symmetric mul12!
       Let's support plain fixed-period first AND swap-period for mul12!).
    Because the sum is invariant under rot12(., 1), we ONLY need to enforce the 12 basis pairs (i=0, j=0..11)!!
    Wait: for Wronskian (xy, xy^2), output = (M[0][j], M[0][(j+1)%12])!
    """
    t0 = time.time()
    sh = SatHelper()
    n_halves = 2 if is_wronskian else 1
    total_terms = sum(orbit_periods)
    protos = []
    for p in orbit_periods:
        u = sh.vars(12)
        v = sh.vars(12)
        ws = [sh.vars(12) for _ in range(n_halves)]
        if p < 12:
            for k in range(12):
                k2 = (k + p) % 12
                if k < k2:
                    sh.s.add_clause([-u[k], u[k2]]); sh.s.add_clause([u[k], -u[k2]])
                    sh.s.add_clause([-v[k], v[k2]]); sh.s.add_clause([v[k], -v[k2]])
                    for w in ws:
                        sh.s.add_clause([-w[k], w[k2]]); sh.s.add_clause([w[k], -w[k2]])
        # Non-triviality: u != 0, v != 0
        sh.s.add_clause(u)
        sh.s.add_clause(v)
        protos.append((p, u, v, ws))

    # Symmetry breaking: for first full-12 orbit, fix bit 0 of u[0] = 1 (can always rotate orbit so bit 0 is 1!)
    if orbit_periods and orbit_periods[0] == 12:
        sh.s.add_clause([protos[0][1][0]])

    # Enforce ONLY i = 0, j = 0..11! (By cyclic invariance, all 144 pairs (i, j) follow identically!)
    # Contribution of prototype (p, u, v, ws) shifted by s (0 <= s < p) at (i=0, j):
    #   rot(u, s) has bit 0 equal to u[(0 - s) % 12]!
    #   rot(v, s) has bit j equal to v[(j - s) % 12]!
    #   rot(w, s) has bit o equal to w[(o - s) % 12]!
    for j in range(12):
        # Precompute scalar products uv_{r, s} = u_r[(-s)%12] & v_r[(j-s)%12]
        uv_list = []
        for p, u, v, ws in protos:
            for s in range(p):
                uv_list.append((sh.add_and(u[(-s) % 12], v[(j - s) % 12]), ws, s))
        targets = [M[0][j]] + ([M[0][(j + 1) % 12]] if is_wronskian else [])
        for h in range(n_halves):
            tgt = targets[h]
            for o in range(12):
                terms = [sh.add_and(uv, ws[h][(o - s) % 12]) for uv, ws, s in uv_list]
                sh.add_xor_list(terms, (tgt >> o) & 1)

    res, model, st = sh.solve(budget)
    dt = time.time() - t0
    val = lambda x: 1 if model[x - 1] > 0 else 0
    witness = None
    if res is True:
        # Expand full list of terms and verify ALL 144 basis pairs independently!
        terms = []
        for p, u, v, ws in protos:
            u0 = sum(val(u[k]) << k for k in range(12))
            v0 = sum(val(v[k]) << k for k in range(12))
            w0 = [sum(val(ws[h][k]) << k for k in range(12)) for h in range(n_halves)]
            for s in range(p):
                us = rot12(u0, s)
                vs = rot12(v0, s)
                ws_val = rot12(w0[0], s) | ((rot12(w0[1], s) << 12) if is_wronskian else 0)
                terms.append((us, vs, ws_val))
        # Verify ALL 144 (i, j)!
        for i in range(12):
            for j in range(12):
                got = 0
                for us, vs, wv in terms:
                    if ((us >> i) & 1) and ((vs >> j) & 1):
                        got ^= wv
                exp = M[i][j] | ((M[i][(j + 1) % 12] << 12) if is_wronskian else 0)
                assert got == exp, f"VERIFY FAIL at ({i},{j}): got {got}, exp {exp}"
        witness = terms
    sh.close()
    status = "SAT (EXACT 144/144 VERIFIED!!)" if res is True else ("UNSAT (PROVED!)" if res is False else "TIMEOUT")
    print(f"  [Frob12 Bil] {name:20s} orbits={orbit_periods} (R={total_terms:2d}) -> {status:30s} "
          f"({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
    return status, witness


def solve_frob_polarized(name, M, is_wronskian, step, orbit_periods, budget=300000):
    """Search for order-(12/step) Frobenius-invariant POLARIZED (rank <= 2 cross-matrices)
    decomposition of mul12 (e.g. R = 24, 23, 22 with step=2 [order 6] or step=3 [order 4])
    or Wronskian (xy, xy^2) (e.g. R = 36, 42, 48 with step=1 [order 12])!
    Each prototype r has period p (multiple of step? Actually orbit has p elements shifted by 0, step, 2*step, ..., (p-1)*step!).
    Wait: each orbit of size p under rot12(., step) satisfies p | (12 // step) and prototype invariant under rot12(., p*step)!
    """
    t0 = time.time()
    sh = SatHelper()
    n_halves = 2 if is_wronskian else 1
    total_terms = sum(orbit_periods)
    protos = []
    for p in orbit_periods:
        a = sh.vars(12); b = sh.vars(12); c = sh.vars(12); d = sh.vars(12)
        ws = [sh.vars(12) for _ in range(n_halves)]
        per_bits = p * step
        assert 12 % per_bits == 0
        if per_bits < 12:
            for k in range(12):
                k2 = (k + per_bits) % 12
                if k < k2:
                    for vec in (a, b, c, d, *ws):
                        sh.s.add_clause([-vec[k], vec[k2]]); sh.s.add_clause([vec[k], -vec[k2]])
        protos.append((p, a, b, c, d, ws))

    # Enforce i in 0..step-1, j in 0..11!
    for i in range(step):
        for j in range(12):
            cr_list = []
            for p, a, b, c, d, ws in protos:
                for q in range(p):
                    s = (q * step) % 12
                    t1 = sh.add_and(a[(i - s) % 12], d[(j - s) % 12])
                    t2 = sh.add_and(c[(i - s) % 12], b[(j - s) % 12])
                    cr_list.append((sh.add_xor2(t1, t2), ws, s))
            targets = [M[i][j]] + ([M[i][(j + 1) % 12]] if is_wronskian else [])
            for h in range(n_halves):
                tgt = targets[h]
                for o in range(12):
                    terms = [sh.add_and(cr, ws[h][(o - s) % 12]) for cr, ws, s in cr_list]
                    sh.add_xor_list(terms, (tgt >> o) & 1)

    res, model, st = sh.solve(budget)
    dt = time.time() - t0
    val = lambda x: 1 if model[x - 1] > 0 else 0
    witness = None
    if res is True:
        terms = []
        for p, a, b, c, d, ws in protos:
            a0 = sum(val(a[k]) << k for k in range(12))
            b0 = sum(val(b[k]) << k for k in range(12))
            c0 = sum(val(c[k]) << k for k in range(12))
            d0 = sum(val(d[k]) << k for k in range(12))
            w0 = [sum(val(ws[h][k]) << k for k in range(12)) for h in range(n_halves)]
            for q in range(p):
                s = (q * step) % 12
                wv = rot12(w0[0], s) | ((rot12(w0[1], s) << 12) if is_wronskian else 0)
                terms.append((rot12(a0, s), rot12(b0, s), rot12(c0, s), rot12(d0, s), wv))
        for i in range(12):
            for j in range(12):
                got = 0
                for av, bv, cv, dv, wv in terms:
                    bit = (((av >> i) & 1) & ((dv >> j) & 1)) ^ (((cv >> i) & 1) & ((bv >> j) & 1))
                    if bit: got ^= wv
                exp = M[i][j] | ((M[i][(j + 1) % 12] << 12) if is_wronskian else 0)
                assert got == exp, f"POL VERIFY FAIL at ({i},{j})"
        witness = terms
    sh.close()
    status = "SAT (EXACT 144/144 VERIFIED!!)" if res is True else ("UNSAT (PROVED!)" if res is False else "TIMEOUT")
    print(f"  [Frob{12//step:2d} Pol] {name:20s} orbits={orbit_periods} (R={total_terms:2d}) -> {status:30s} "
          f"({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
    return status, witness


def main():
    alpha, cols, to_nb, M = find_normal_basis_12()
    print(f"GF(2^12) normal basis alpha={alpha} (mod 0x1053), Frobenius symmetry verified!\n", flush=True)
    saved = {"alpha": alpha, "cols": cols, "to_nb": to_nb, "witnesses": {}}

    print("=== 1. ASYMMETRIC FROB-12 BILINEAR mul12 (< 42!) ===", flush=True)
    for orbs in [[12, 12, 12], [12, 12, 12, 3], [12, 12, 12, 4], [12, 12, 12, 4, 1], [12, 12, 12, 3, 2], [12, 12, 12, 6]]:
        st, wit = solve_frob_bilinear("mul12", M, False, orbs, budget=200000)
        if wit:
            saved["witnesses"][f"mul12_bil_{orbs}"] = wit

    print("\n=== 2. FROB-12 BILINEAR WRONSKIAN (xy, xy^2) (< 62!) ===", flush=True)
    for orbs in [[12, 12, 12, 12], [12, 12, 12, 12, 6], [12, 12, 12, 12, 12]]:
        st, wit = solve_frob_bilinear("wronskian", M, True, orbs, budget=200000)
        if wit:
            saved["witnesses"][f"wr_bil_{orbs}"] = wit

    print("\n=== 3. FROB-6 & FROB-4 POLARIZED mul12 (R = 24, 23, 22!) ===", flush=True)
    for step, orbs in [(2, [6, 6, 6, 6]), (2, [6, 6, 6, 3, 2]), (3, [4, 4, 4, 4, 4, 4]), (3, [4, 4, 4, 4, 4, 2, 1])]:
        st, wit = solve_frob_polarized("mul12", M, False, step, orbs, budget=150000)
        if wit:
            saved["witnesses"][f"mul12_pol_s{step}_{orbs}"] = wit

    print("\n=== 4. FROB-12 POLARIZED WRONSKIAN (R = 36, 42, 48!) ===", flush=True)
    for orbs in [[12, 12, 12], [12, 12, 12, 6], [12, 12, 12, 12]]:
        st, wit = solve_frob_polarized("wronskian", M, True, 1, orbs, budget=150000)
        if wit:
            saved["witnesses"][f"wr_pol_{orbs}"] = wit

    with open("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_sub275b_alggeom/frob_sat_results.json", "w") as f:
        json.dump(saved, f, indent=2)
    print("\nALL DONE! Saved frob_sat_results.json", flush=True)


if __name__ == "__main__":
    main()
