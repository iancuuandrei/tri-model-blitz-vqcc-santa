# SPDX-License-Identifier: Apache-2.0
"""Exploit the exact low-degree Shannon splits discovered in probe_shannon_crack.py:
  1. rot14 split on var 0 (v1): A1(M=26, deg=3), B=A0^A1(M=24, deg=3, wt=5/24) on ONLY 5 vars!
     Also rot14 split on var 2 (v3): A1(M=28, deg=3)!
     Check exact MC(A1), MC(B), joint MC(A1, B), AND SAT for 4-AND rot14 with g0..g2 avoiding var 0!
  2. w22 (= isomorphic to q18!) split on var 0 (v5): A1(M=42, deg=3), B(M=34, deg=3), A0(M=53, deg=4)!
     AND split on var 5 (v0): B(M=37, deg=3, wt=5/37)!
     Check exact MC(A1), MC(B), AND SAT for 5-AND w22 avoiding var 0 / var 1 / var 2 / var 5!
"""
import sys, time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, min_quad_rank
from solve_rot14_gr5 import CNF, build_general_mc_sat, extract_solution, verify_solution
from probe_shannon_crack import shannon_split


def solve_mc_sat(name, M, ones, xs, yt, k_and, conf_limit=100000, avoid_var=None, avoid_gates=()):
    n = len(xs)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(n)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]
    def constr(cnf, vd):
        if avoid_var is not None:
            for t in avoid_gates:
                cnf.add(-vd['lx'][t][avoid_var])
                cnf.add(-vd['rx'][t][avoid_var])
    t0 = time.time()
    cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, n, k_and, extra_constraints=constr)
    with Cadical195(bootstrap_with=cnf.cl) as s:
        s.conf_budget(conf_limit)
        res = s.solve_limited()
        dt = time.time() - t0
        if res is True:
            mset = set(l for l in s.get_model() if l > 0)
            gates, out = extract_solution(mset, vd, n, k_and)
            ok = verify_solution(gates, out, M, ones, xs, yt)
            print(f"  *** SAT!! {name} (k={k_and}) verified={ok} in {dt:.2f}s ***", flush=True)
            print(f"      gates={gates}\n      out={out}", flush=True)
            return gates, out
        elif res is False:
            print(f"  UNSAT: {name} (k={k_and}) in {dt:.2f}s", flush=True)
        else:
            print(f"  BUDGET({conf_limit}): {name} (k={k_and}) in {dt:.2f}s", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13

    ins_rot14 = vbits[1:] + [(R15 >> 8) & 1]
    y_rot14 = s14 ^ s15
    ins_w22 = [vbits[5], vbits[4], vbits[3], vbits[2], vbits[1], vbits[0], w21]

    print("=== 1. rot14 split on var 0 (v1): check MC(A1), MC(B), and 4-AND rot14! ===", flush=True)
    A0_r, A1_r, B_r = shannon_split("rot14", ins_rot14, y_rot14, 0)
    solve_mc_sat("rot14_v1_A1", *A1_r, 2, conf_limit=100000)
    solve_mc_sat("rot14_v1_B", *B_r, 2, conf_limit=100000)
    solve_mc_sat("rot14_v1_A0", *A0_r, 3, conf_limit=100000)

    cv_r = care_bitvecs(ins_rot14, y_rot14)
    for var_i, nm in [(0, "v1"), (2, "v3"), (1, "v2")]:
        solve_mc_sat(f"rot14_4T_avoid_{nm}_g012", *cv_r, 4, conf_limit=150000, avoid_var=var_i, avoid_gates=(0, 1, 2))
        solve_mc_sat(f"rot14_4T_avoid_{nm}_g01", *cv_r, 4, conf_limit=150000, avoid_var=var_i, avoid_gates=(0, 1))

    print("\n=== 2. w22 (= q18!) split on var 0 (v5) and var 5 (v0): check MC(A1), MC(B), and 5-AND w22! ===", flush=True)
    A0_w, A1_w, B_w = shannon_split("w22", ins_w22, w22, 0)
    solve_mc_sat("w22_v5_A1", *A1_w, 2, conf_limit=100000)
    solve_mc_sat("w22_v5_A1", *A1_w, 3, conf_limit=100000)
    solve_mc_sat("w22_v5_B", *B_w, 2, conf_limit=100000)
    solve_mc_sat("w22_v5_B", *B_w, 3, conf_limit=100000)

    _, _, B_v0 = shannon_split("w22", ins_w22, w22, 5)
    solve_mc_sat("w22_v0_B", *B_v0, 2, conf_limit=100000)
    solve_mc_sat("w22_v0_B", *B_v0, 3, conf_limit=100000)

    cv_w = care_bitvecs(ins_w22, w22)
    for var_i, nm in [(0, "v5"), (1, "v4"), (2, "v3"), (5, "v0")]:
        solve_mc_sat(f"w22_5T_avoid_{nm}_g0123", *cv_w, 5, conf_limit=150000, avoid_var=var_i, avoid_gates=(0, 1, 2, 3))
        solve_mc_sat(f"w22_5T_avoid_{nm}_g012", *cv_w, 5, conf_limit=150000, avoid_var=var_i, avoid_gates=(0, 1, 2))


if __name__ == "__main__":
    main()
