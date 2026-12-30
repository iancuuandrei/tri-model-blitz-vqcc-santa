# SPDX-License-Identifier: Apache-2.0
"""Fast bounded CaDiCaL195 minimum-AND synthesis for:
  1. L = 7 RECOVER(c1) via `q3(a5) mod 16` (5 inputs, 32 rows, 4 outputs with multi-valid freedom!)
     + `q2(a6) mod 8` (6 inputs, 64 rows, 3 outputs with multi-valid freedom!)
  2. Exact 5-bit cubic `m5_ex(A, B, D, E, F)` -> 5 outputs (AND base-3 `(q_M, r_M, m_h)`)!
  3. L = 6 LIFT.populate(C[4], C[3], C[2]) on (a4..a0, c1, c10) [73 care rows, 7 inputs, 3 outputs]!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from synth_l7_lift_recover import solve_mc_bounded, eval_sol, fmt_sol


def solve_mc_multivalid(X, valid_mask, k, conf_limit=200000):
    """Exact MC XOR-AND SAT solver where row `r` may output ANY integer `v in 0..(2^m - 1)`
    satisfying `valid_mask[r, v] == True`!"""
    M, n = X.shape
    n_vals = valid_mask.shape[1]
    m = (n_vals - 1).bit_length()
    nxt = 1
    def nv():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    L_c = [nv() for _ in range(k)]
    R_c = [nv() for _ in range(k)]
    L = [[nv() for _ in range(n + g)] for g in range(k)]
    R = [[nv() for _ in range(n + g)] for g in range(k)]
    O_c = [nv() for _ in range(m)]
    O = [[nv() for _ in range(n + k)] for _ in range(m)]
    clauses = []

    def add_xor(lits, rhs):
        if not lits:
            if rhs: clauses.append([])
            return
        cur = lits[0]
        for lit in lits[1:-1]:
            aux = nv()
            clauses.append([-aux, cur, lit])
            clauses.append([-aux, -cur, -lit])
            clauses.append([aux, -cur, lit])
            clauses.append([aux, cur, -lit])
            cur = aux
        if len(lits) == 1:
            clauses.append([cur if rhs else -cur])
        else:
            b = lits[-1]
            if rhs:
                clauses.append([cur, b]); clauses.append([-cur, -b])
            else:
                clauses.append([-cur, b]); clauses.append([cur, -b])

    def add_and_var(a, b):
        z = nv()
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
        return z

    for row in range(M):
        t_vars = []
        for g in range(k):
            l_terms = [L_c[g]]; r_terms = [R_c[g]]
            for j in range(n):
                if X[row, j]:
                    l_terms.append(L[g][j]); r_terms.append(R[g][j])
            for j in range(g):
                l_terms.append(add_and_var(L[g][n + j], t_vars[j]))
                r_terms.append(add_and_var(R[g][n + j], t_vars[j]))
            lv = nv(); rv = nv()
            add_xor(l_terms + [lv], 0); add_xor(r_terms + [rv], 0)
            t_vars.append(add_and_var(lv, rv))
        y_vars = []
        for o in range(m):
            o_terms = [O_c[o]]
            for j in range(n):
                if X[row, j]: o_terms.append(O[o][j])
            for j in range(k):
                o_terms.append(add_and_var(O[o][n + j], t_vars[j]))
            yv = nv()
            add_xor(o_terms + [yv], 0)
            y_vars.append(yv)
        # Forbid every invalid value `v` (where valid_mask[row, v] is False)!
        for v in range(n_vals):
            if not valid_mask[row, v]:
                # Clause: NOT (y_0 == bit0(v) AND ... AND y_{m-1} == bit_{m-1}(v))
                clauses.append([(-y_vars[o] if ((v >> o) & 1) else y_vars[o]) for o in range(m)])

    t0 = time.time()
    with Cadical195(bootstrap_with=clauses) as solver:
        solver.conf_budget(conf_limit)
        sat = solver.solve_limited()
        dt = time.time() - t0
        if sat is True:
            mod = set(v for v in solver.get_model() if v > 0)
            sol = dict(
                k=k,
                gates=[
                    (
                        int(L_c[g] in mod),
                        [j for j in range(n + g) if L[g][j] in mod],
                        int(R_c[g] in mod),
                        [j for j in range(n + g) if R[g][j] in mod],
                    )
                    for g in range(k)
                ],
                outs=[
                    (int(O_c[o] in mod), [j for j in range(n + k) if O[o][j] in mod])
                    for o in range(m)
                ],
            )
            return sol, True, dt
        return None, sat, dt


def main():
    # 1. Exact L = 7 RECOVER(c1) via `q3(a5) mod 16` (5 inputs, 32 rows, 4 outputs!)
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    hp = np.minimum(1528, np.rint((2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)).astype(np.int64))
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    Tn = To[reach] + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1
    l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1
    a5 = mn >> 6
    b3 = l5 + 2 * l6 + 4 * c0

    valid5 = np.ones((32, 16), dtype=bool)
    for r in range(16):
        ok = (((r - b3) >> 3) & 1) == c1
        valid5[a5[~ok], r] = False

    X5 = np.column_stack([((np.arange(32) >> b) & 1) for b in (4, 3, 2, 1, 0)]).astype(np.uint8)
    print("=== 1. SAT SYNTHESIS: L = 7 RECOVER(c1) `q3(a5) mod 16` (5 inputs, 32 rows, 4 outputs!) ===", flush=True)
    for k_and in (4, 5, 6, 7, 8):
        sol, sat, dt = solve_mc_multivalid(X5, valid5, k_and, conf_limit=250000)
        print(f"  k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            Y_got = eval_sol(sol, X5)
            q_val = Y_got[:, 0] + 2 * Y_got[:, 1] + 4 * Y_got[:, 2] + 8 * Y_got[:, 3]
            errs = int(np.sum((((q_val[a5] - b3) >> 3) & 1) != c1))
            print(f"  VERIFIED errs = {errs} / {len(c1)}!! (+3 ANDs for 3-bit borrow -> TOTAL {k_and+3} ANDs = {k_and+3}.00 T!!)", flush=True)
            print(fmt_sol(sol, ["a4", "a3", "a2", "a1", "a0"], ["q0", "q1", "q2", "q3"]), flush=True)
            break

    # 2. Exact 5-bit cubic `m5_ex(A, B, D, E, F)` -> 5 outputs (32 rows!)
    b = np.arange(32, dtype=np.int64)
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    Y_m5 = np.column_stack([((m5_ex >> bi) & 1) for bi in range(5)]).astype(np.uint8)
    print("\n=== 2. SAT SYNTHESIS: EXACT 5-BIT CUBIC `m5_ex(A,B,D,E,F)` (5 inputs, 32 rows, 5 outputs) ===", flush=True)
    for k_and in (5, 6, 7, 8, 9):
        sol, sat, dt = solve_mc_bounded(X5, Y_m5, k_and, conf_limit=200000)
        print(f"  k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X5), Y_m5)
            print(fmt_sol(sol, ["A", "B", "D", "E", "F"], ["m0", "m1", "m2", "m3", "m4"]), flush=True)
            break

    # 3. Also test `M_P = m5_ex >> 1` (ONLY 4 BITS `0..8`! Integer-P cubic!)
    M_P = m5_ex >> 1
    Y_mp = np.column_stack([((M_P >> bi) & 1) for bi in range(4)]).astype(np.uint8)
    print("\n=== 3. SAT SYNTHESIS: INTEGER-P CUBIC `M_P = m5_ex >> 1` (5 inputs, 32 rows, 4 outputs) ===", flush=True)
    for k_and in (3, 4, 5, 6):
        sol, sat, dt = solve_mc_bounded(X5, Y_mp, k_and, conf_limit=200000)
        print(f"  k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X5), Y_mp)
            print(fmt_sol(sol, ["A", "B", "D", "E", "F"], ["M0", "M1", "M2", "M3"]), flush=True)
            break


if __name__ == "__main__":
    main()
