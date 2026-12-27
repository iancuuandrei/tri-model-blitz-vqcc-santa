"""Fast exact CaDiCaL 1.9.5 SAT probes for open algebraic questions in DQI [4095, 4025, 71]:
  1. Non-bilinear unrestricted-depth MC of GF(8) multiplication at R=5 (vs bilinear rank 6)!
     If SAT -> breaks GF(2^12) mul to 35 ANDs (-24.5k T)! If UNSAT -> formal proof that depth>=2
     over F_2 cannot beat bilinear rank 6 for GF(8) mul!
  2. Non-bilinear unrestricted-depth MC of x^3 and x^5 in GF(64) (for cubic tower GF(64)/GF(4) inv6 <= 15)!
  3. Direct-sum phase complexity (mod degree <= 2, i.e., free CZs!) of:
       - AND_3(x) ^ AND_3(y): naive = 2 CCZ (or 1 CCX? test R=1!)
       - AND_4(x) ^ AND_4(y): naive = 4 (2 CCX + 2 CCZ; test R=2, 3!)
     AND Boolean MC of AND_3(x) ^ AND_3(y) (naive = 4; test R=3!)!
     Crucial test for whether Chien coset-sum phase Phi_S = XOR_{x in S} [D(x)=0]*p_x can EVER beat 11*|S|!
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


def solve_slp_boolean(n_in, target_tts, R, allow_const=True, conflicts=500000, phase_mod_deg2=False):
    """Synthesize R arbitrary-depth AND gates on n_in binary inputs to compute target_tts.
    If phase_mod_deg2=True (single target), allows adding an arbitrary degree-2 quadratic phase
    (all CZs on inputs + all pairs of inputs + all gate*input CZs? Wait: in a quantum phase circuit
    with R CCX/AND gates and FREE CZs on ALL live wires (inputs + gate outputs!), the final phase
    can be ANY quadratic polynomial in (x_0..x_{n-1}, g_0..g_{R-1})!!
    Wait: a CZ between g_r and g_s or between g_r and x_i is FREE (0 Toffolis) IF g_r is kept live!
    WAIT A SECOND! Check that carefully:
      - Using R CCX gates gives g_0..g_{R-1}.
      - Then applying arbitrary free CZs on (x, g) produces ANY degree-2 polynomial in (x, g):
        sum_{i<j} q_{ij} x_i x_j + sum_{r,i} p_{ri} g_r x_i + sum_{r<s} u_{rs} g_r g_s + linear!
      - Wait: if you uncompute g_r by HMR, each HMR creates a random linear mask on g_r, which is
        paid by a classical-controlled CZ on its two controls (0 T), ONLY IF g_r's controls are still live!
        Even stronger: if you ALSO allow a final CCZ, that's 1 more T gate (so R CCX + 0 CCZ = R T-gates
        with arbitrary free CZs on (x, g)! Wait: a CCZ(a,b,c) is equivalent to computing g=a&b (1 CCX) + CZ(g,c)!!
        SO R TOTAL TOFFOLI-LIKE GATES (CCX + CCZ) = AT MOST R AND GATES FOLLOWED BY ARBITRARY FREE CZs ON (x, g)!!
    """
    N = 1 << n_in
    k_out = len(target_tts)
    c = CNF()
    a_var = [[c.v() for _ in range(n_in + g)] for g in range(R)]
    b_var = [[c.v() for _ in range(n_in + g)] for g in range(R)]
    cL = [c.v() if allow_const else None for _ in range(R)]
    cR = [c.v() if allow_const else None for _ in range(R)]

    if not phase_mod_deg2:
        out_var = [[c.v() for _ in range(n_in + R)] for _ in range(k_out)]
        out_c = [c.v() if allow_const else None for _ in range(k_out)]
    else:
        assert k_out == 1
        M = n_in + R
        # Arbitrary quadratic form on all M wires (inputs + gates)!
        # Note: diagonal = linear terms; upper triangle = pairwise CZs!
        q_lin = [c.v() for _ in range(M)]
        q_const = c.v() if allow_const else None
        q_pair = {}
        for i in range(M):
            for j in range(i + 1, M):
                q_pair[(i, j)] = c.v()

    for x in range(N):
        sig = [(True, (x >> s) & 1) for s in range(n_in)]
        for g in range(R):
            def build_lin(coeffs, cvar):
                lits = []
                if cvar is not None:
                    lits.append(cvar)
                for s, cv in enumerate(coeffs):
                    is_c, val = sig[s]
                    if is_c:
                        if val == 1:
                            lits.append(cv)
                    else:
                        p = c.v()
                        c.add_and(cv, val, p)
                        lits.append(p)
                if not lits:
                    return (True, 0)
                res = c.v()
                c.add_xor([res] + lits, 0)
                return (False, res)
            Lv = build_lin(a_var[g], cL[g])
            Rv = build_lin(b_var[g], cR[g])
            if Lv[0] and Rv[0]:
                gv = (True, Lv[1] & Rv[1])
            elif Lv[0]:
                gv = Rv if Lv[1] == 1 else (True, 0)
            elif Rv[0]:
                gv = Lv if Rv[1] == 1 else (True, 0)
            else:
                z = c.v()
                c.add_and(Lv[1], Rv[1], z)
                gv = (False, z)
            sig.append(gv)

        if not phase_mod_deg2:
            for bit in range(k_out):
                tgt = (target_tts[bit] >> x) & 1
                lits = []
                if out_c[bit] is not None:
                    lits.append(out_c[bit])
                for s, cv in enumerate(out_var[bit]):
                    is_c, val = sig[s]
                    if is_c:
                        if val == 1: lits.append(cv)
                    else:
                        p = c.v()
                        c.add_and(cv, val, p)
                        lits.append(p)
                c.add_xor(lits, tgt)
        else:
            tgt = (target_tts[0] >> x) & 1
            lits = []
            if q_const is not None:
                lits.append(q_const)
            M = n_in + R
            for i in range(M):
                is_c, val = sig[i]
                if is_c:
                    if val == 1: lits.append(q_lin[i])
                else:
                    p = c.v(); c.add_and(q_lin[i], val, p); lits.append(p)
            for i in range(M):
                ci, vi = sig[i]
                if ci and vi == 0: continue
                for j in range(i + 1, M):
                    cj, vj = sig[j]
                    if cj and vj == 0: continue
                    qv = q_pair[(i, j)]
                    if ci and cj:
                        lits.append(qv)
                    elif ci:
                        p = c.v(); c.add_and(qv, vj, p); lits.append(p)
                    elif cj:
                        p = c.v(); c.add_and(qv, vi, p); lits.append(p)
                    else:
                        t1 = c.v(); c.add_and(vi, vj, t1)
                        p = c.v(); c.add_and(qv, t1, p); lits.append(p)
            c.add_xor(lits, tgt)

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=c.cl) as solver:
        solver.conf_budget(conflicts)
        res = solver.solve_limited()
        dt = time.monotonic() - t0
        cf = solver.accum_stats().get('conflicts', 0)
        if res is True:
            mod = set(l for l in solver.get_model() if l > 0)
            gates = []
            for g in range(R):
                am = sum((1 << s) for s, v in enumerate(a_var[g]) if v in mod)
                bm = sum((1 << s) for s, v in enumerate(b_var[g]) if v in mod)
                cl = 1 if (cL[g] is not None and cL[g] in mod) else 0
                cr = 1 if (cR[g] is not None and cR[g] in mod) else 0
                gates.append((am, cl, bm, cr))
            return "SAT", dt, cf, gates
        return ("UNSAT" if res is False else "TIMEOUT"), dt, cf, None


def main():
    results = {}

    # 1. Unrestricted non-bilinear arbitrary-depth MC of GF(8) multiplication!
    print("=== 1. NON-BILINEAR ARBITRARY-DEPTH MC OF GF(8) MUL (6 bits in, 3 bits out) ===", flush=True)
    tt_mul8 = [0, 0, 0]
    for z in range(64):
        x, y = z & 7, z >> 3
        p = mul_gf(3, 0x0B, x, y)
        for b in range(3):
            if (p >> b) & 1: tt_mul8[b] |= 1 << z
    for R in (5, 6):
        st, dt, cf, g = solve_slp_boolean(6, tt_mul8, R, allow_const=True, conflicts=400000)
        print(f"  GF(8) mul arbitrary-depth MC <= {R} (const=1): {st} ({dt:.2f}s, conf={cf})", flush=True)
        results[f"gf8_mul_mc_{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, gates=g)
        if st == "SAT":
            break

    # 2. Exact MC of x^3 and x^5 in GF(64) (key building blocks for inv6 <= 15!)
    print("\n=== 2. EXACT MC OF x^3 AND x^5 IN GF(64) (6 bits in, 6 bits out) ===", flush=True)
    for exp in (3, 5):
        tts = [0] * 6
        for x in range(64):
            y = pow_gf(6, 0x43, x, exp)
            for b in range(6):
                if (y >> b) & 1: tts[b] |= 1 << x
        for R in (5, 6, 7, 8, 9):
            st, dt, cf, g = solve_slp_boolean(6, tts, R, allow_const=False, conflicts=250000)
            print(f"  GF(64) x^{exp} MC <= {R} (const=0): {st} ({dt:.2f}s, conf={cf})", flush=True)
            results[f"gf64_pow{exp}_mc_{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, gates=g)
            if st == "SAT":
                break

    # 3. Direct-sum phase-circuit complexity (with arbitrary free CZs on all inputs + gate wires!)
    print("\n=== 3. DIRECT-SUM PHASE COMPLEXITY (WITH FREE CZs ON ALL WIRES!) ===", flush=True)
    # 3a: AND_3(x) ^ AND_3(y) on 6 vars: single AND_3 phase needs 1 T-gate (1 CCZ = 1 CCX + CZ).
    #     Does AND_3(x) ^ AND_3(y) need 2 T-gates, or can 1 AND gate + free CZs do it?!
    tt_and3x2 = 0
    for z in range(64):
        v = (1 if (z & 7) == 7 else 0) ^ (1 if ((z >> 3) & 7) == 7 else 0)
        if v: tt_and3x2 |= 1 << z
    for R in (1, 2):
        st, dt, cf, g = solve_slp_boolean(6, [tt_and3x2], R, allow_const=True, conflicts=200000, phase_mod_deg2=True)
        print(f"  Phase(AND_3(x) ^ AND_3(y)) with R={R} T-gates + free CZs: {st} ({dt:.2f}s, conf={cf})", flush=True)
        results[f"phase_and3x2_R{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, gates=g)
        if st == "SAT":
            break

    # 3b: AND_4(x) ^ AND_4(y) on 8 vars: single AND_4 phase needs 2 T-gates (1 CCX + 1 CCZ = 2 ANDs + CZ?
    #     WAIT! Check single AND_4 phase with free CZ on (x, g)!
    #     Compute g0 = x0 & x1 (1 CCX), g1 = x2 & x3 (1 CCX), then CZ(g0, g1) = g0 & g1 = x0 x1 x2 x3!!
    #     WAIT A SECOND!! For 1 copy of AND_4, 2 CCX + 1 free CZ gives AND_4 phase in R=2 T-gates!
    #     So 2 copies of AND_4 naively take R=4 T-gates! Can R=3 T-gates + free CZs compute AND_4(x) ^ AND_4(y)?!
    tt_and4x2 = 0
    for z in range(256):
        v = (1 if (z & 15) == 15 else 0) ^ (1 if ((z >> 4) & 15) == 15 else 0)
        if v: tt_and4x2 |= 1 << z
    for R in (2, 3, 4):
        st, dt, cf, g = solve_slp_boolean(8, [tt_and4x2], R, allow_const=True, conflicts=250000, phase_mod_deg2=True)
        print(f"  Phase(AND_4(x) ^ AND_4(y)) with R={R} T-gates + free CZs: {st} ({dt:.2f}s, conf={cf})", flush=True)
        results[f"phase_and4x2_R{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, gates=g)
        if st == "SAT":
            break

    # 3c: Boolean MC (non-phase!) of AND_3(x) ^ AND_3(y): naive = 4 ANDs, test R=3!
    for R in (3, 4):
        st, dt, cf, g = solve_slp_boolean(6, [tt_and3x2], R, allow_const=True, conflicts=250000, phase_mod_deg2=False)
        print(f"  Boolean MC(AND_3(x) ^ AND_3(y)) <= {R}: {st} ({dt:.2f}s, conf={cf})", flush=True)
        results[f"bool_and3x2_R{R}"] = dict(status=st, sec=round(dt, 2), conflicts=cf, gates=g)
        if st == "SAT":
            break

    (OUT_DIR / "sat_probes_1.json").write_text(json.dumps(results, indent=2))
    print("\nSaved sat_probes_1.json!")


if __name__ == "__main__":
    main()
