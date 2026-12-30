# SPDX-License-Identifier: Apache-2.0
"""Fast, budget-bounded PySAT exact synthesis + structural audit of:
  1. Design A's 9 HEAD functions (exact MC via CaDiCaL with conf_budget)
  2. Shared hidden ANDs between (rot17, rot16, rot15, rot14, w22) and (f17, f16, f15, w23)
  3. Exact care-set comparison of m=6 vs m=7 for w22, w23, rot14..17
  4. Hybrid 23-bit / 24-bit HEAD forward (allocating z at init vs t=17 vs t=16 vs t=15 vs t=14)
  5. Exact degree / complexity check for w21(v, R13[16..21])
"""
import sys
import time
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, min_quad_rank, eval_aff
from mc_sat import CNFBuilder, extract_care_table


def solve_sat_mc(X, y, n_int, n_out, conf_limit=80000, solver_name="cadical195"):
    """Exact SAT check for (n_int internal ANDs, n_out output-only ANDs) with deterministic conflict budget."""
    M, n = X.shape
    cnf = CNFBuilder()
    L_int, R_int, Lc_int, Rc_int = [], [], [], []
    for g in range(n_int):
        dim = n + g
        L_int.append([cnf.var() for _ in range(dim)])
        R_int.append([cnf.var() for _ in range(dim)])
        Lc_int.append(cnf.var())
        Rc_int.append(cnf.var())
    dim_all = n + n_int
    L_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_out)]
    R_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_out)]
    Lc_out = [cnf.var() for _ in range(n_out)]
    Rc_out = [cnf.var() for _ in range(n_out)]
    O_lin = [cnf.var() for _ in range(dim_all)]
    O_const = cnf.var()

    for p in range(M):
        xp = X[p]
        a_vals = []
        for g in range(n_int):
            lt = [Lc_int[g]] + [L_int[g][i] for i in range(n) if xp[i]]
            rt = [Rc_int[g]] + [R_int[g][i] for i in range(n) if xp[i]]
            for j in range(g):
                lt.append(cnf.eq_and(L_int[g][n + j], a_vals[j]))
                rt.append(cnf.eq_and(R_int[g][n + j], a_vals[j]))
            a_vals.append(cnf.eq_and(cnf.eq_xor_list(lt), cnf.eq_xor_list(rt)))
        ot = [O_const] + [O_lin[i] for i in range(n) if xp[i]]
        for j in range(n_int):
            ot.append(cnf.eq_and(O_lin[n + j], a_vals[j]))
        for h in range(n_out):
            lt = [Lc_out[h]] + [L_out[h][i] for i in range(n) if xp[i]]
            rt = [Rc_out[h]] + [R_out[h][i] for i in range(n) if xp[i]]
            for j in range(n_int):
                lt.append(cnf.eq_and(L_out[h][n + j], a_vals[j]))
                rt.append(cnf.eq_and(R_out[h][n + j], a_vals[j]))
            ot.append(cnf.eq_and(cnf.eq_xor_list(lt), cnf.eq_xor_list(rt)))
        ov = cnf.eq_xor_list(ot)
        cnf.add(ov if y[p] else -ov)

    t0 = time.time()
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        s.conf_budget(conf_limit)
        res = s.solve_limited()
        dt = time.time() - t0
        if res is True:
            model = set(v for v in s.get_model() if v > 0)
            def dec(vl, cv):
                return ([i for i, v in enumerate(vl) if v in model], 1 if cv in model else 0)
            sol = dict(
                n=n,
                internal=[(dec(L_int[g], Lc_int[g]), dec(R_int[g], Rc_int[g])) for g in range(n_int)],
                output_ands=[(dec(L_out[h], Lc_out[h]), dec(R_out[h], Rc_out[h])) for h in range(n_out)],
                lin_out=dec(O_lin, O_const),
                cost=n_int + n_out,
            )
            # Verify!
            vals = [X[:, i].copy() for i in range(n)]
            def ev(bits, cb):
                out = np.full(M, cb, dtype=np.uint8)
                for i in bits: out ^= vals[i]
                return out
            for l, r in sol["internal"]:
                vals.append(ev(*l) & ev(*r))
            out = ev(*sol["lin_out"])
            for l, r in sol["output_ands"]:
                out ^= (ev(*l) & ev(*r))
            assert np.array_equal(out, y)
            return "SAT", sol, dt
        elif res is False:
            return "UNSAT", None, dt
        else:
            return "BUDGET", None, dt


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    print("=== 1. Exact SAT test on Design A non-tight HEAD functions ===", flush=True)
    targets = [
        ("A fwd w23 (old 4T -> try 3T)", vbits[1:] + [s14], s15, [(2, 1)]),
        ("A rev rot15 (old 4T -> try 3T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, [(2, 1)]),
        ("A rev rot14 (old 5T -> try 4T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, [(3, 1), (2, 2)]),
        ("A rev w22 (old 6T -> try 4T,5T)", vbits + [s13], s14, [(3, 1), (3, 2), (2, 3)]),
    ]
    for name, ins, y, configs in targets:
        X, yc = extract_care_table(ins, y)
        for ni, no in configs:
            st, sol, dt = solve_sat_mc(X, yc, ni, no, conf_limit=150000)
            print(f"  {name:34s} (int={ni}, out={no}, tot={ni+no}): {st:6s} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                print(f"    SOLUTION: {sol}", flush=True)
                break

    print("\n=== 2. Check SHARED hidden ANDs across (f17, f16, f15) and (rot17, rot16, rot15) ===", flush=True)
    # Wait: in f17, f16, f15, the input v[2..5] is IDENTICAL across all 3! Only z changes!
    # Check if a SINGLE pure-v quadratic product g(v2..5) makes f17, f16, or f15 drop from 3T to 2T!
    ones = None
    for label, ins, y, old in [
        ("f17(v2..5,z)", vbits[2:] + [(R18 >> 9) & 1], s17, 3),
        ("f16(v2..5,z)", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16, 3),
        ("f15(v2..5,z)", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15, 3),
        ("rot17(v2..5,r22)", vbits[2:] + [(R18 >> 8) & 1], s17, 4),
    ]:
        # Test EVERY pure-v quadratic product g = L1(v2..5) & L2(v2..5)!
        # Wait: on 4 bits v2..5, there are only 2^5=32 affine forms -> <= 400 distinct products!
        X, yc = extract_care_table(ins, y)
        M = len(yc)
        v4 = [X[:, i] for i in range(4)]
        zcol = X[:, 4]
        aff4 = []
        for m in range(2, 32):
            col = np.full(M, m & 1, dtype=np.uint8)
            for i in range(4):
                if (m >> (i + 1)) & 1:
                    col ^= v4[i]
            aff4.append((m, col))
        seen = set()
        hits = []
        for i in range(len(aff4)):
            for j in range(i + 1, len(aff4)):
                if (aff4[i][0] & ~1) == (aff4[j][0] & ~1): continue
                g = aff4[i][1] & aff4[j][1]
                gk = g.tobytes()
                if gk in seen: continue
                seen.add(gk)
                # Check if (v2..5, z, g) has a 1-AND or 2-AND circuit!
                # First check quadratic rank in (v2..5, z, g)!
                o_int = (1 << M) - 1
                def b2i(a):
                    w = 0
                    for idx, bit in enumerate(a):
                        if bit: w |= 1 << idx
                    return w
                xs_i = [b2i(c) for c in v4 + [zcol, g]]
                r0 = min_quad_rank(o_int, xs_i, b2i(yc))
                if r0 is not None and r0[0] <= 2:
                    hits.append((aff4[i][0], aff4[j][0], r0[0]))
        print(f"  {label:18s} with 1 pure-v2..5 product g -> quad hits (<=2T): {len(hits)}, min_rk={min((h[2] for h in hits), default=None)}", flush=True)

    print("\n=== 3. Check 23-bit HEAD forward (z allocated late) vs 24-bit ===", flush=True)
    # Wait: if z is NOT allocated until t=15 (so init, t=17, t=16 are 23-bit, saving -3T on adders+init!),
    # can we compute z = R16[23] right BEFORE t=15 from (v[1..5], R16[22])?
    cv_z16 = care_bitvecs(vbits[1:] + [(R16 >> 8) & 1], (R16 >> 9) & 1)
    cv_z17 = care_bitvecs(vbits[1:] + [(R17 >> 8) & 1], (R17 >> 9) & 1)
    cv_z15 = care_bitvecs(vbits[1:] + [(R15 >> 8) & 1], (R15 >> 9) & 1)
    print(f"  R17[9] from (v1..5, R17[8]): {'CONFLICTS' if cv_z17 is None else cv_z17[0]}")
    print(f"  R16[9] from (v1..5, R16[8]): {'CONFLICTS' if cv_z16 is None else cv_z16[0]}")
    print(f"  R15[9]=s14 from (v1..5, R15[8]): {'CONFLICTS' if cv_z15 is None else cv_z15[0]}")
    cv_z15_full = care_bitvecs(vbits + [(R15 >> 8) & 1], (R15 >> 9) & 1)
    print(f"  R15[9]=s14 from (v0..5, R15[8]): {'CONFLICTS' if cv_z15_full is None else cv_z15_full[0]}")

    print("\n=== 4. Check shared hidden ANDs for END phase debts (w23, w24) from (v1..5, s14) ===", flush=True)
    h_val = (4096 + (Xs >> 1)) // d
    w23 = (h_val >> 1) & 1
    w24 = (h_val >> 2) & 1
    # Check if w23 and w24 share 2 hidden ANDs on (v1..5, s14)!
    X, y23 = extract_care_table(vbits[1:] + [s14], w23)
    _, y24 = extract_care_table(vbits[1:] + [s14], w24)
    # Check exact SAT for w24 with 2 internal ANDs + 2 output ANDs (quadratic in (x, a0, a1)!)
    st24, sol24, dt24 = solve_sat_mc(X, y24, 2, 2, conf_limit=150000)
    print(f"  END w24(v1..5, s14) (int=2, out=2): {st24} ({dt24:.2f}s)", flush=True)
    st24_3, sol24_3, dt24_3 = solve_sat_mc(X, y24, 2, 3, conf_limit=150000)
    print(f"  END w24(v1..5, s14) (int=2, out=3): {st24_3} ({dt24_3:.2f}s)", flush=True)

if __name__ == "__main__":
    main()
