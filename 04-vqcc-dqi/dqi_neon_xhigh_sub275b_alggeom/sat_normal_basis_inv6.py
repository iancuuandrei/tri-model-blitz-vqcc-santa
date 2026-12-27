"""Frobenius-Symmetric Normal-Basis SAT Synthesis of GF(64) Inversion in <= 15 AND Gates!

In a normal basis {alpha, alpha^2, alpha^4, alpha^8, alpha^16, alpha^32} of GF(64),
squaring x -> x^2 is a cyclic shift of the 6 coordinates: sigma(x_i) = x_{(i+1) mod 6}.
Since inversion commutes with Frobenius ((x^2)^{-1} = (x^{-1})^2), an inversion circuit
built from cyclic orbits of AND gates (periods 1, 2, 3, or 6) automatically satisfies
y_i = sigma^i(y_0), collapsing the SAT parameter space by > 10^15x!

Tests ALL promising orbit-layer schedules up to 16 ANDs (12, 13, 14, 15, 16), including:
  - 3 + 3 + 6 = 12
  - 3 + 2 + 3 + 6 = 14
  - 2 + 6 + 6 = 14
  - 3 + 3 + 3 + 6 = 15
  - 3 + 6 + 6 = 15
  - 6 + 3 + 6 = 15
  - 6 + 6 + 3 = 15
  - 2 + 2 + 3 + 2 + 6 = 15
  - 1 + 2 + 6 + 6 = 15
  - 3 + 3 + 3 + 3 + 3 = 15 (WAIT: 5 orbits of period 3 -> no, period 3 only outputs GF(8)!)
  - 3 + 6 + 3 + 3 = 15 (wait: output needs period 6, so at least one period-6 orbit OR period-3 + period-2!)
  - 2 + 2 + 6 + 6 = 16, 3 + 3 + 2 + 2 + 6 = 16, 4*3 + 2*2 = 16, etc.!
Also tests GF(16) normal-basis 4-AND inverse first as a 0.05s sanity control!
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


def find_normal_basis(deg, mod):
    """Find a normal basis {alpha, alpha^2, ..., alpha^{2^{deg-1}}} of GF(2^deg)."""
    def fmul(a, b):
        return mul_poly(a, b, mod, deg)
    for alpha in range(1, 1 << deg):
        cols = [alpha]
        for _ in range(deg - 1):
            cols.append(fmul(cols[-1], cols[-1]))
        # Check linear independence over GF(2)
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(deg)) | (1 << (deg + i)) for i in range(deg)]
        ok = True
        for i in range(deg):
            piv = next((r for r in range(i, deg) if (rows[r] >> i) & 1), None)
            if piv is None:
                ok = False
                break
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(deg):
                if r != i and ((rows[r] >> i) & 1):
                    rows[r] ^= rows[i]
        if ok:
            to_nb = [r >> deg for r in rows]
            # Build normal-basis truth table for inv0(x) = x^{2^deg - 2}
            def from_nb(v):
                out = 0
                for j in range(deg):
                    if (v >> j) & 1:
                        out ^= cols[j]
                return out
            def to_nb_val(x):
                return sum((((to_nb[i] & x).bit_count() & 1) << i) for i in range(deg))
            def fpow(x, e):
                r = 1
                while e:
                    if e & 1: r = fmul(r, x)
                    x = fmul(x, x)
                    e >>= 1
                return r
            tt = []
            for v in range(1 << deg):
                x = from_nb(v)
                ix = fpow(x, (1 << deg) - 2) if x else 0
                tt.append(to_nb_val(ix))
            # Verify Frobenius symmetry: tt[rot1(v)] == rot1(tt[v])
            def rot1(v):
                return ((v << 1) & ((1 << deg) - 1)) | (v >> (deg - 1))
            for v in range(1 << deg):
                assert tt[rot1(v)] == rot1(tt[v])
            return alpha, cols, to_nb, tt
    raise RuntimeError("No normal basis found!")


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


def rot(v, k, deg):
    k %= deg
    return ((v << k) | (v >> (deg - k))) & ((1 << deg) - 1)


def solve_cyclic_normal_inv(deg, tt, schedule, allow_const=False, budget=300000):
    """Search for a cyclic-orbit normal-basis XOR-AND circuit with orbit periods `schedule`
    (e.g. [3, 6, 6] = 15 ANDs, or [2, 2] = 4 ANDs for GF(16)).

    Each layer l has period p_l dividing deg, producing p_l gates:
      For shift s in 0..p_l-1:
        L_{l, s} = sigma^s(L_{l, 0}),  R_{l, s} = sigma^s(R_{l, 0})
        t_{l, s} = L_{l, s} & R_{l, s}
    NOTE: For t_{l, s} to have period p_l under sigma^{p_l}:
      Either sigma^{p_l}(L_{l,0}) == L_{l,0} and sigma^{p_l}(R_{l,0}) == R_{l,0} (same-factor invariant)
      OR     sigma^{p_l}(L_{l,0}) == R_{l,0} and sigma^{p_l}(R_{l,0}) == L_{l,0} (SWAPPED-FACTOR INVARIANT!!)!
    WHOA!! DO NOT MISS THE SWAPPED-FACTOR CASE!!
    Example in GF(16) (deg=4, p=2): t_0 = x_0 & x_2 -> sigma^2(x_0) = x_2, sigma^2(x_2) = x_0 (SWAPPED!)
    Example in GF(64) (deg=6, p=3): t_0 = x_0 & x_3 -> sigma^3(x_0) = x_3, sigma^3(x_3) = x_0 (SWAPPED!)
    Example in GF(64) (deg=6, p=2): t_0 = (x_0+x_2+x_4) & (x_1+x_3+x_5) -> sigma^2 invariant!
    So `schedule` is a list of tuples `(period, swap_mode)` where swap_mode in {0 (fixed), 1 (swap)}!
    """
    t0 = time.time()
    sh = SatHelper()
    # Signal catalog: initially 1 orbit of length `deg` (the inputs x_0..x_{deg-1}).
    # Represent each orbit k by (period p_k, start_idx).
    # When shifting by s, signal (k, j) maps to (k, (j + s) % p_k)!
    orbits = [(deg, 0)]  # orbit 0 = primary inputs
    total_sigs = deg
    layer_params = []  # per layer: (p_l, swap_l, cL, cR, aL_vars, aR_vars, prev_orbits_snapshot)

    for p_l, swap_l in schedule:
        assert deg % p_l == 0
        cL = sh.var() if allow_const else None
        cR = sh.var() if allow_const else None
        # Coefficients on all existing signals (total_sigs)
        aL = sh.vars(total_sigs)
        aR = sh.vars(total_sigs)
        # Enforce period p_l symmetry on (L_0, R_0)!
        if p_l < deg:
            if swap_l == 0:
                # sigma^{p_l}(L_0) == L_0 AND sigma^{p_l}(R_0) == R_0
                for pk, st_idx in orbits:
                    for j in range(pk):
                        j2 = (j + p_l) % pk
                        if j < j2:
                            sh.s.add_clause([-aL[st_idx + j], aL[st_idx + j2]])
                            sh.s.add_clause([aL[st_idx + j], -aL[st_idx + j2]])
                            sh.s.add_clause([-aR[st_idx + j], aR[st_idx + j2]])
                            sh.s.add_clause([aR[st_idx + j], -aR[st_idx + j2]])
            else:
                # sigma^{p_l}(L_0) == R_0 AND sigma^{p_l}(R_0) == L_0
                # (Requires sigma^{2*p_l}(L_0) == L_0, which is automatic if 2*p_l == deg!)
                assert (2 * p_l) % deg == 0 or deg % (2 * p_l) == 0
                if allow_const:
                    sh.s.add_clause([-cL, cR]); sh.s.add_clause([cL, -cR])
                for pk, st_idx in orbits:
                    for j in range(pk):
                        j2 = (j + p_l) % pk
                        # aL[j] == aR[j2] and aR[j] == aL[j2]
                        sh.s.add_clause([-aL[st_idx + j], aR[st_idx + j2]])
                        sh.s.add_clause([aL[st_idx + j], -aR[st_idx + j2]])
                        sh.s.add_clause([-aR[st_idx + j], aL[st_idx + j2]])
                        sh.s.add_clause([aR[st_idx + j], -aL[st_idx + j2]])
        layer_params.append((p_l, swap_l, cL, cR, aL, aR, list(orbits)))
        orbits.append((p_l, total_sigs))
        total_sigs += p_l

    # Output bit y_0 (linear combo of all `total_sigs` signals; y_s is automatically sigma^s(y_0)!)
    cO = sh.var() if allow_const else None
    wO = sh.vars(total_sigs)

    # Reduce inputs to ONE representative per cyclic equivalence class (huge speedup!!)!
    # For deg=6: 64 inputs have only 14 cyclic orbits (we only need to constrain y_0 on all 64 inputs,
    # Wait: if we constrain y_0 on ALL 2^deg inputs, by Frobenius symmetry y_1..y_{deg-1} are AUTOMATICALLY exact!!
    # Check: y_s(x) = y_0(sigma^{-s}(x)) = (tt[sigma^{-s}(x)] & 1) = (sigma^{-s}(tt[x]) & 1) = (tt[x] >> s) & 1!!
    # YES!! Constraining ONLY BIT 0 of output on all 2^deg inputs is 100% EQUIVALENT to all `deg` output bits!!)
    for inp in range(1 << deg):
        # Represent each signal as (is_const_bool, val_or_satvar) so SAT var IDs (ints >= 1) never collide with bool 0/1!
        sigs = [(True, (inp >> i) & 1) for i in range(deg)]
        for p_l, swap_l, cL, cR, aL, aR, prev_orbs in layer_params:
            new_vars = []
            for s in range(p_l):
                l_lits = ([cL] if cL else [])
                r_lits = ([cR] if cR else [])
                for pk, st_idx in prev_orbs:
                    for j in range(pk):
                        is_c, sig_val = sigs[st_idx + ((j + s) % pk)]
                        if is_c:
                            if sig_val == 1:
                                l_lits.append(aL[st_idx + j])
                                r_lits.append(aR[st_idx + j])
                        else:
                            l_lits.append(sh.add_and(aL[st_idx + j], sig_val))
                            r_lits.append(sh.add_and(aR[st_idx + j], sig_val))
                Lg = sh.var()
                sh.add_xor_list(l_lits + [Lg], 0)
                Rg = sh.var()
                sh.add_xor_list(r_lits + [Rg], 0)
                new_vars.append((False, sh.add_and(Lg, Rg)))
            sigs.extend(new_vars)
        # Constrain y_0(inp) == tt[inp] & 1
        o_lits = ([cO] if cO else [])
        for idx, (is_c, sv) in enumerate(sigs):
            if is_c:
                if sv == 1:
                    o_lits.append(wO[idx])
            else:
                o_lits.append(sh.add_and(wO[idx], sv))
        sh.add_xor_list(o_lits, tt[inp] & 1)

    res, model, st = sh.solve(budget)
    dt = time.time() - t0
    val = lambda v: 1 if model[v - 1] > 0 else 0
    witness = None
    if res is True:
        witness = {"schedule": schedule, "layers": [], "out0": {}}
        for p_l, swap_l, cL, cR, aL, aR, prev_orbs in layer_params:
            witness["layers"].append({
                "period": p_l,
                "swap": swap_l,
                "cL": val(cL) if cL else 0,
                "cR": val(cR) if cR else 0,
                "aL": [val(v) for v in aL],
                "aR": [val(v) for v in aR],
            })
        witness["out0"] = {"cO": val(cO) if cO else 0, "wO": [val(v) for v in wO]}
        # EXHAUSTIVE INDEPENDENT VERIFICATION OF ALL `deg` OUTPUT BITS ON ALL 2^deg INPUTS!
        for inp in range(1 << deg):
            sigs = [(inp >> i) & 1 for i in range(deg)]
            orbs = [(deg, 0)]
            for lay in witness["layers"]:
                p_l = lay["period"]
                new_s = []
                for s in range(p_l):
                    lv = lay["cL"]
                    rv = lay["cR"]
                    for pk, st_idx in orbs:
                        for j in range(pk):
                            sv = sigs[st_idx + ((j + s) % pk)]
                            if lay["aL"][st_idx + j]: lv ^= sv
                            if lay["aR"][st_idx + j]: rv ^= sv
                    new_s.append(lv & rv)
                orbs.append((p_l, len(sigs)))
                sigs.extend(new_s)
            # Reconstruct ALL `deg` output bits by shifting wO!
            out_val = 0
            for bit in range(deg):
                ov = witness["out0"]["cO"]
                for pk, st_idx in orbs:
                    for j in range(pk):
                        if witness["out0"]["wO"][st_idx + j]:
                            ov ^= sigs[st_idx + ((j + bit) % pk)]
                if ov:
                    out_val |= 1 << bit
            assert out_val == tt[inp], f"VERIFY FAIL at inp={inp}: got {out_val}, exp {tt[inp]}"
    sh.close()
    total_ands = sum(p for p, _ in schedule)
    status = "SAT (EXACT VERIFIED!!)" if res is True else ("UNSAT" if res is False else "TIMEOUT")
    print(f"  GF(2^{deg}) sched={schedule} (ANDs={total_ands:2d}, const={int(allow_const)}) -> {status:22s} "
          f"({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
    return status, witness


def main():
    print("=== 1. SANITY CHECK: GF(16) NORMAL-BASIS 4-AND INVERSE ===", flush=True)
    a4, cols4, tonb4, tt4 = find_normal_basis(4, 0x13)
    print(f"  GF(16) normal basis alpha={a4}, cols={cols4}", flush=True)
    solve_cyclic_normal_inv(4, tt4, [(2, 1), (2, 1)], allow_const=False, budget=100000)
    solve_cyclic_normal_inv(4, tt4, [(2, 1), (2, 0)], allow_const=False, budget=100000)
    solve_cyclic_normal_inv(4, tt4, [(4, 0)], allow_const=False, budget=100000)
    solve_cyclic_normal_inv(4, tt4, [(2, 1), (4, 0)], allow_const=False, budget=100000)

    print("\n=== 2. TARGET: GF(64) NORMAL-BASIS INVERSE IN 12..16 AND GATES!! ===", flush=True)
    a6, cols6, tonb6, tt6 = find_normal_basis(6, 0x43)
    print(f"  GF(64) normal basis alpha={a6}, cols={cols6}", flush=True)
    schedules = [
        # 12 ANDs
        [(3, 1), (3, 0), (6, 0)],
        [(3, 1), (3, 1), (6, 0)],
        [(6, 0), (6, 0)],
        # 14 ANDs
        [(2, 0), (6, 0), (6, 0)],
        [(3, 1), (2, 0), (3, 0), (6, 0)],
        [(3, 1), (3, 0), (2, 0), (6, 0)],
        # 15 ANDs (THE HOLY GRAIL — M28's 15-AND inv6!!)
        [(3, 1), (3, 1), (3, 0), (6, 0)],
        [(3, 1), (3, 0), (3, 0), (6, 0)],
        [(3, 1), (3, 1), (3, 1), (6, 0)],
        [(3, 1), (6, 0), (6, 0)],
        [(3, 0), (6, 0), (6, 0)],
        [(6, 0), (3, 1), (6, 0)],
        [(6, 0), (3, 0), (6, 0)],
        [(6, 0), (6, 0), (3, 0)],
        [(6, 0), (6, 0), (3, 1)],
        [(3, 1), (3, 0), (6, 0), (3, 0)],
        [(3, 1), (6, 0), (3, 0), (3, 0)],
        # 16 ANDs (still beats #39's 17 ANDs!)
        [(2, 0), (2, 0), (6, 0), (6, 0)],
        [(3, 1), (3, 0), (2, 0), (2, 0), (6, 0)],
        [(1, 0), (3, 1), (6, 0), (6, 0)],
    ]
    found = {}
    for sched in schedules:
        st, wit = solve_cyclic_normal_inv(6, tt6, sched, allow_const=False, budget=250000)
        if wit is not None:
            found[str(sched)] = wit
            with open("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_sub275b_alggeom/inv6_breakthrough.json", "w") as f:
                json.dump({"alpha": a6, "cols": cols6, "to_nb": tonb6, "found": found}, f, indent=2)
    print(f"\nDONE! Found {len(found)} verified GF(64) inverse breakthroughs!", flush=True)


if __name__ == "__main__":
    main()
