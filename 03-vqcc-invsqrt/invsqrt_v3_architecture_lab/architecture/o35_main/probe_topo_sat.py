# SPDX-License-Identifier: Apache-2.0
"""Fast fixed-topology SAT search on ALL 6 non-tight Boolean functions in MAIN + END.digits/restore:
  1. HEAD fwd w23 (4->3T, also END.digits w23! -> -2.0T if SAT!)
  2. HEAD rev rot15 (4->3T -> -1.0T!)
  3. END restore q19 (4->3T -> -1.0T!)
  4. HEAD rev rot14 (5->4T, all 3 deg-5 topologies T1, T2, T3 -> -1.0T!)
  5. END restore q18 (6.5->6.0T zero-HMR 2-wire / 5.5T shear / 5.0T -> -0.5 to -1.5T!)
  6. HEAD rev w22 (6->5T -> -1.0T!)
"""
import sys
import time
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

import formulae
import invsqrt_fw_chiprog as CP
from fast_synth import load_cache, care_bitvecs
from mc_sat import CNFBuilder, extract_care_table


def solve_fixed_topo(name, X, y, n_gates, topo_rules, n_out_extra=0, conf_limit=150000):
    """Exact SAT with fixed DAG topology rules:
    topo_rules: list of (g, side, idx, val) forcing L[g][idx]=val (side='L') or R[g][idx]=val (side='R'),
    where idx >= n refers to earlier gates.
    n_out_extra: number of extra output-only ANDs (0 => output = lin(x, g_0..g_{G-2}) ^ g_{G-1}).
    """
    M, n = X.shape
    G = n_gates
    cnf = CNFBuilder()
    L, R, Lc, Rc = [], [], [], []
    for g in range(G):
        dim = n + g
        L.append([cnf.var() for _ in range(dim)])
        R.append([cnf.var() for _ in range(dim)])
        Lc.append(cnf.var())
        Rc.append(cnf.var())
        cnf.add(*L[g])
        cnf.add(*R[g])

    for g, side, idx, val in topo_rules:
        v = L[g][idx] if side == "L" else R[g][idx]
        cnf.add(v if val else -v)

    # Break L[0] < R[0] on inputs 0..n-1
    eq_prev = None
    for i in range(n):
        if eq_prev is None:
            cnf.add(-L[0][i], R[0][i])
            eq_prev = cnf.eq_xor2(L[0][i], R[0][i])
        else:
            cnf.add(eq_prev, -L[0][i], R[0][i])
            d_i = cnf.eq_xor2(L[0][i], R[0][i])
            nv = cnf.var()
            cnf.add(-eq_prev, nv); cnf.add(-d_i, nv); cnf.add(eq_prev, d_i, -nv)
            eq_prev = nv

    dim_all = n + G
    L_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_out_extra)]
    R_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_out_extra)]
    Lc_out = [cnf.var() for _ in range(n_out_extra)]
    Rc_out = [cnf.var() for _ in range(n_out_extra)]
    O_lin = [cnf.var() for _ in range(dim_all if n_out_extra > 0 else n + G - 1)]
    O_const = cnf.var()

    for p in range(M):
        xp = X[p]
        a_vals = []
        for g in range(G):
            lt = [Lc[g]] + [L[g][i] for i in range(n) if xp[i]]
            rt = [Rc[g]] + [R[g][i] for i in range(n) if xp[i]]
            for j in range(g):
                lt.append(cnf.eq_and(L[g][n + j], a_vals[j]))
                rt.append(cnf.eq_and(R[g][n + j], a_vals[j]))
            a_vals.append(cnf.eq_and(cnf.eq_xor_list(lt), cnf.eq_xor_list(rt)))
        if n_out_extra == 0:
            ot = [O_const, a_vals[G - 1]] + [O_lin[i] for i in range(n) if xp[i]]
            for j in range(G - 1):
                ot.append(cnf.eq_and(O_lin[n + j], a_vals[j]))
        else:
            ot = [O_const] + [O_lin[i] for i in range(n) if xp[i]]
            for j in range(G):
                ot.append(cnf.eq_and(O_lin[n + j], a_vals[j]))
            for h in range(n_out_extra):
                lt = [Lc_out[h]] + [L_out[h][i] for i in range(n) if xp[i]]
                rt = [Rc_out[h]] + [R_out[h][i] for i in range(n) if xp[i]]
                for j in range(G):
                    lt.append(cnf.eq_and(L_out[h][n + j], a_vals[j]))
                    rt.append(cnf.eq_and(R_out[h][n + j], a_vals[j]))
                ot.append(cnf.eq_and(cnf.eq_xor_list(lt), cnf.eq_xor_list(rt)))
        ov = cnf.eq_xor_list(ot)
        cnf.add(ov if y[p] else -ov)

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=cnf.clauses) as s:
        s.conf_budget(conf_limit)
        res = s.solve_limited()
        dt = time.time() - t0
        if res is True:
            model = set(v for v in s.get_model() if v > 0)
            dec = lambda vl, cv: ([i for i, v in enumerate(vl) if v in model], 1 if cv in model else 0)
            sol = dict(
                gates=[(dec(L[g], Lc[g]), dec(R[g], Rc[g])) for g in range(G)],
                out_extra=[(dec(L_out[h], Lc_out[h]), dec(R_out[h], Rc_out[h])) for h in range(n_out_extra)],
                out_lin=dec(O_lin, O_const),
            )
            # Verify!
            vals = [X[:, i].copy() for i in range(n)]
            def ev(bits, cb):
                o = np.full(M, cb, dtype=np.uint8)
                for i in bits: o ^= vals[i]
                return o
            for l, r in sol["gates"]:
                vals.append(ev(*l) & ev(*r))
            out = ev(*sol["out_lin"])
            if n_out_extra == 0:
                out ^= vals[n + G - 1]
            else:
                for l, r in sol["out_extra"]:
                    out ^= ev(*l) & ev(*r)
            assert np.array_equal(out, y)
            print(f"  {name:38s}: SAT!! ({dt:.2f}s) -> {sol}", flush=True)
            return sol
        elif res is False:
            print(f"  {name:38s}: PROVED UNSAT!! ({dt:.2f}s)", flush=True)
            return "UNSAT"
        else:
            print(f"  {name:38s}: BUDGET ({dt:.2f}s)", flush=True)
            return "BUDGET"


def main():
    print("=== 0. Check CP.schedule_acc on formulae.q18, w22, q19, w23 ===", flush=True)
    for nm, n_in in [("q18", 7), ("w22", 7), ("q19", 6), ("w23", 6)]:
        prog = getattr(formulae, nm)
        for b in (2, 3):
            sc = CP.schedule(prog, n_in, b)
            sca = CP.schedule_acc(prog, n_in, b)
            print(f"  {nm} (budget={b}): schedule={sc[0] if sc else None}, schedule_acc={sca[0] if sca else None}")

    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    R13 = 16384 + u13s - (4 * h + 3 - 2 * s13) * d; s12 = (R13 < 0).astype(np.int64)

    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13; w20 = 1 - s12

    print("\n=== 1. Fixed-Topology 3-AND SAT for w23, rot15, q19 (ALL deg=4!) ===", flush=True)
    # Only 2 topologies reach deg=4 in 3 ANDs:
    #   Topo P (parallel): g0(x,x), g1(x,x), g2 = (L2^g0)&(R2^g1)
    #   Topo C (chain):    g0(x,x), g1=(L1^g0)&R1(x), g2=(L2^g1)&R2(x,g0)
    for label, ins, y in [
        ("fwd/END w23 (old 4T -> 3T)", vbits[1:] + [s14], s15),
        ("rev rot15 (old 4T -> 3T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16),
        ("END q19 (old 4T -> 3T)", [vbits[2], w21, w22, w23, w24, w25], vbits[3]),
    ]:
        X, yc = extract_care_table(ins, y)
        n = X.shape[1]
        topo_P = [
            (1, "L", n, 0), (1, "R", n, 0),
            (2, "L", n, 1), (2, "L", n + 1, 0),
            (2, "R", n, 0), (2, "R", n + 1, 1),
        ]
        topo_C = [
            (1, "L", n, 1), (1, "R", n, 0),
            (2, "L", n + 1, 1), (2, "R", n + 1, 0),
        ]
        rP = solve_fixed_topo(f"{label} [Topo P]", X, yc, 3, topo_P, conf_limit=200000)
        if isinstance(rP, dict): continue
        rC = solve_fixed_topo(f"{label} [Topo C]", X, yc, 3, topo_C, conf_limit=200000)

    print("\n=== 2. Fixed-Topology 4-AND SAT for rot14 (old 5T -> 4T, deg=5!) ===", flush=True)
    # Only 3 topologies reach deg=5 in 4 ANDs:
    #   T1: g0(x,x), g1(x,x), g2=(L^g0)&(R^g1) [deg4], g3=(L^g2)&R(x,g0,g1) [deg5]
    #   T2: g0(x,x), g1=(L^g0)&R(x) [deg3], g2(x,x) [deg2], g3=(L^g1)&(R^g2) [deg5]
    #   T3: g0(x,x), g1=(L^g0)&R(x) [deg3], g2=(L^g1)&R(x,g0) [deg4], g3=(L^g2)&R(x,g0,g1) [deg5]
    X14, y14 = extract_care_table(vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15)
    n = X14.shape[1]
    topo_T1 = [
        (1, "L", n, 0), (1, "R", n, 0),
        (2, "L", n, 1), (2, "L", n + 1, 0), (2, "R", n, 0), (2, "R", n + 1, 1),
        (3, "L", n + 2, 1), (3, "R", n + 2, 0),
    ]
    topo_T2 = [
        (1, "L", n, 1), (1, "R", n, 0),
        (2, "L", n, 0), (2, "L", n + 1, 0), (2, "R", n, 0), (2, "R", n + 1, 0),
        (3, "L", n + 1, 1), (3, "L", n + 2, 0), (3, "R", n + 1, 0), (3, "R", n + 2, 1),
    ]
    topo_T3 = [
        (1, "L", n, 1), (1, "R", n, 0),
        (2, "L", n + 1, 1), (2, "R", n + 1, 0),
        (3, "L", n + 2, 1), (3, "R", n + 2, 0),
    ]
    for tname, rules in [("T1", topo_T1), ("T2", topo_T2), ("T3", topo_T3)]:
        r = solve_fixed_topo(f"rev rot14 (5->4T) [{tname}]", X14, y14, 4, rules, conf_limit=200000)
        if isinstance(r, dict): break

    print("\n=== 3. Check 2-wire zero-HMR q18 (6.5->6.0T or 5.0T!): g0 erased before g2! ===", flush=True)
    # In a 2-clean-wire zero-HMR circuit with 3 internal ANDs (g0, g1, g2):
    #   g0(x, x) -> t0; g1(x, g0) -> t1; erase g0 (t0 free!); g2(x, g1) -> t0;
    #   output = quad(x, g1, g2) with 2 or 3 output ANDs (NO g0 in g2 or output!!)!
    X18, y18 = extract_care_table([vbits[1], w20, w21, w22, w23, w24, w25], vbits[2])
    n18 = X18.shape[1]
    print(f"  q18 care set: M={len(y18)}, n={n18}")
    # Notice: if g2 and output NEVER use g0, we can encode that directly!
    # Try n_gates=3 (g0, g1, g2) with g2 NOT using g0, AND n_out_extra=2 (5T) or 3 (6T) NOT using g0!
    # Wait: let's test n_out_extra=2 (5T!) with g0 excluded from g2 (small check first!)
    rules_q18 = [
        (1, "L", n18, 1), (1, "R", n18, 0),
        (2, "L", n18, 0), (2, "R", n18, 0),  # g2 does NOT use g0!
        (2, "L", n18 + 1, 1), (2, "R", n18 + 1, 0),
    ]
    # Also test 2-internal-AND + 3-output-AND = 5T and 2-internal + 4-output = 6T for q18!
    solve_fixed_topo("END q18 (2int+3out=5T) [chain]", X18, y18, 2, [(1, "L", n18, 1), (1, "R", n18, 0)], n_out_extra=3, conf_limit=120000)
    solve_fixed_topo("END q18 (2int+3out=5T) [par]", X18, y18, 2, [(1, "L", n18, 0), (1, "R", n18, 0)], n_out_extra=3, conf_limit=120000)

if __name__ == "__main__":
    main()
