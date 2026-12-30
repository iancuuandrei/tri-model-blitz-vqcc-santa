# SPDX-License-Identifier: Apache-2.0
"""Smart structured synthesis for:
  1. w21 subfunctions (Q00: 57 cares on 6 vars, H1: 85 cares on 7 vars, H0: 106 cares on 7 vars,
     V1: 90 cares on 7 vars) — targeting < 11.25 T total for w21 on 3 clean wires (+ optional HMR)!
  2. BM_HEAD SPEC[13] (5 T -> 4 T?) on m=7 (check exact care set & CaDiCaL 4-AND!).
  3. ROOT j=6+j=5 (6-bit reversible map, 48 inputs, 5 T -> 4 T? -> -2 T fwd+rev!).
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from pysat.solvers import Solver
from probe_w21_synth import get_w21_table, solve_k_and_sat

def eval_sol(X, sol):
    M, n = X.shape
    k_int = len(sol["cA"])
    vals = [X[:, j].copy() for j in range(n)]
    for i in range(k_int):
        la = np.full(M, sol["cA"][i][0], dtype=np.uint8)
        lb = np.full(M, sol["cB"][i][0], dtype=np.uint8)
        for j in range(len(vals)):
            if sol["cA"][i][1 + j]: la ^= vals[j]
            if sol["cB"][i][1 + j]: lb ^= vals[j]
        vals.append(la & lb)
    out = np.full(M, sol["oL"][0], dtype=np.uint8)
    for j in range(len(vals)):
        if sol["oL"][1 + j]: out ^= vals[j]
    for r in range(len(sol["oA"])):
        ra = np.full(M, sol["oA"][r][0], dtype=np.uint8)
        rb = np.full(M, sol["oB"][r][0], dtype=np.uint8)
        for j in range(len(vals)):
            if sol["oA"][r][1 + j]: ra ^= vals[j]
            if sol["oB"][r][1 + j]: rb ^= vals[j]
        out ^= (ra & rb)
    return out

def main():
    X, y, mp = get_w21_table()
    # X col 0 = s11, cols 1..7 = v[0..6]
    v6 = X[:, 7]; v5 = X[:, 6]

    print("=== 1. Synthesize w21 subfunctions (Q00, H1, Q11^Q10, Q01^Q10, V1) ===", flush=True)
    # Q00: v6=0, v5=0 (57 cares, 6 vars: s11, v0..v4)
    m_q00 = (v6 == 0) & (v5 == 0)
    X_q00, y_q00 = X[m_q00, :6], y[m_q00]
    print(f"  Q00: {X_q00.shape}", flush=True)
    for ki, ko in [(1, 2), (2, 1), (2, 2), (3, 1)]:
        st, dt, sol = solve_k_and_sat(X_q00, y_q00, ki, ko, max_conf=60000)
        print(f"    Q00 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X_q00, sol), y_q00)
            Path(__file__).with_name(f"q00_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # H1: v6=1 (85 cares, 7 vars: s11, v0..v5)
    m_h1 = (v6 == 1)
    X_h1, y_h1 = X[m_h1, :7], y[m_h1]
    print(f"  H1 (v6=1): {X_h1.shape}", flush=True)
    for ki, ko in [(2, 1), (2, 2), (3, 1), (2, 3), (3, 2)]:
        st, dt, sol = solve_k_and_sat(X_h1, y_h1, ki, ko, max_conf=60000)
        print(f"    H1 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X_h1, sol), y_h1)
            Path(__file__).with_name(f"h1_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # V1: v5=1 (90 cares, 7 vars: s11, v0..v4, v6)
    m_v1 = (v5 == 1)
    X_v1 = np.column_stack([X[m_v1, :6], X[m_v1, 7]])
    y_v1 = y[m_v1]
    print(f"  V1 (v5=1): {X_v1.shape}", flush=True)
    for ki, ko in [(2, 2), (3, 1), (2, 3), (3, 2)]:
        st, dt, sol = solve_k_and_sat(X_v1, y_v1, ki, ko, max_conf=60000)
        print(f"    V1 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X_v1, sol), y_v1)
            Path(__file__).with_name(f"v1_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # H0: v6=0 (106 cares, 7 vars: s11, v0..v5)
    m_h0 = (v6 == 0)
    X_h0, y_h0 = X[m_h0, :7], y[m_h0]
    print(f"  H0 (v6=0): {X_h0.shape}", flush=True)
    for ki, ko in [(3, 1), (3, 2), (3, 3), (2, 3), (2, 4)]:
        st, dt, sol = solve_k_and_sat(X_h0, y_h0, ki, ko, max_conf=60000)
        print(f"    H0 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X_h0, sol), y_h0)
            Path(__file__).with_name(f"h0_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # Also test Q00 ^ Q10_ext! (Since Q10 is rank-1, we can subtract Q10 from everything!)
    # Q10 = v2 ^ v3 ^ v4 ^ MAJ(v1, v3, s11) — let's check exact Q10 formula from X!
    m_q10 = (v6 == 1) & (v5 == 0)
    # Q10 has 44 cares; compute exact rank-1 Q10 on all 191 rows!
    st, dt, sol_q10 = solve_k_and_sat(X[m_q10, :6], y[m_q10], 0, 1, max_conf=20000)
    print(f"  Q10 rank-1 check: {st} in {dt:.2f}s", flush=True)
    if sol_q10:
        q10_all = eval_sol(X[:, :6], sol_q10)
        assert np.array_equal(q10_all[m_q10], y[m_q10])
        y_rem = y ^ q10_all
        # Now on Q10, y_rem == 0! Test Q00_rem = y_rem on Q00, and V1_rem = y_rem on v5=1!
        for nm, mask, cols_idx in [
            ("Q00^Q10", m_q00, [0,1,2,3,4,5]),
            ("V1^Q10",  m_v1,  [0,1,2,3,4,5,7]),
            ("H0^Q10",  m_h0,  [0,1,2,3,4,5,6]),
        ]:
            Xm = X[mask][:, cols_idx]; ym = y_rem[mask]
            for ki, ko in [(2, 1), (2, 2), (3, 1), (3, 2)]:
                st2, dt2, s2 = solve_k_and_sat(Xm, ym, ki, ko, max_conf=50000)
                print(f"    {nm:8s} ({ki}+{ko}={ki+ko} T): {st2} in {dt2:.2f}s", flush=True)
                if s2:
                    assert np.array_equal(eval_sol(Xm, s2), ym)
                    Path(__file__).with_name(f"{nm.replace('^','_')}_{ki}_{ko}.json").write_text(json.dumps(s2, indent=2))
                    break

if __name__ == "__main__":
    main()
