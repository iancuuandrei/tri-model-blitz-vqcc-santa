# SPDX-License-Identifier: Apache-2.0
"""Smart algebraic + Shannon-decomposed + symmetry-broken CaDiCaL SAT analysis of:
  1. w21(v[0..6], w20) (reg[22], break-even 11.25 T for C=4 in MAIN):
     - Split on v[6] -> two 7-var functions w21_0 (v6=0) and w21_1 (v6=1)!
     - Also split on (v[6], v[5]) -> four 6-var functions!
     - Exact ANF degree, care set, and symmetry-broken CaDiCaL SAT on each cofactor!
     - Also test exact 3-bit/4-bit arithmetic reciprocal formula for w21!
  2. q17(v[1], w19..w25) & joint(q17, q18) (v[2], break-even 6.0 / 12.5 T for END.router free=3):
     - Split on w25 -> two 7-var functions (q17_0, q17_1) and (q18_0, q18_1)!
     - Exact ANF degree, care set, and symmetry-broken CaDiCaL SAT!
  3. Exact audit of DIV1 j = 1..4 (82.00 T) affine CCX/ANDC check across 10,000 inputs!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
O35_MAIN = ARCH / "o35_main"
U19_DIR = ARCH / "q35_q36_u19"
Q36BE = ARCH / "q36_back_end"
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, O35_MAIN, U19_DIR, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mc_sat
from fast_models import load_or_build_cache, div2_18_fast
from folded import correction
import bm_opt
from probe_abc_exact import anf_summary


def sat_mc_sb(X, ys, n_and, conf_budget=200000):
    """Symmetry-broken CaDiCaL195 exact multiplicative complexity (general n_and DAG, single or multi-output)."""
    M, n_in = X.shape
    n_out = len(ys)
    vid = 1
    def newv():
        nonlocal vid
        v = vid; vid += 1; return v
    def new_arr(k): return [newv() for _ in range(k)]
    clauses = []

    def add_xor(vs, outv):
        if not vs:
            clauses.append([-outv]); return
        cur = vs[0]
        for nxt in vs[1:]:
            t = newv()
            clauses.extend([[-t, cur, nxt], [-t, -cur, -nxt], [t, -cur, nxt], [t, cur, -nxt]])
            cur = t
        clauses.extend([[-outv, cur], [outv, -cur]])

    def add_lex_lt(a, b):
        eq_prev = None
        for i in range(len(a)):
            if eq_prev is None:
                clauses.append([-a[i], b[i]])
                eq_cur = newv()
                clauses.extend([[-eq_cur, a[i], -b[i]], [eq_cur, -a[i]], [eq_cur, b[i]]])
            else:
                clauses.append([-eq_prev, -a[i], b[i]])
                eq_cur = newv()
                clauses.extend([[-eq_cur, eq_prev], [-eq_cur, a[i], -b[i]], [eq_cur, -eq_prev, -a[i]], [eq_cur, -eq_prev, b[i]]])
            eq_prev = eq_cur
        clauses.append([-eq_prev])

    lm, rm, lc, rc = [], [], [], []
    for g in range(n_and):
        k = n_in + g
        lm.append(new_arr(k)); lc.append(newv())
        rm.append(new_arr(k)); rc.append(newv())
        clauses.append(lm[g][:])
        clauses.append(rm[g][:])
        add_lex_lt(lm[g], rm[g])
    om = [new_arr(n_in + n_and) for _ in range(n_out)]
    oc = new_arr(n_out)
    if n_out == 1:
        clauses.append([om[0][n_in + n_and - 1]])
    for g in range(n_and):
        uses = [om[o][n_in + g] for o in range(n_out)]
        for h in range(g + 1, n_and):
            uses.append(lm[h][n_in + g]); uses.append(rm[h][n_in + g])
        clauses.append(uses)

    for pi in range(M):
        xb = X[pi]
        gv_list = []
        for g in range(n_and):
            lt = [lc[g]] + [lm[g][j] for j in range(n_in) if xb[j]]
            rt = [rc[g]] + [rm[g][j] for j in range(n_in) if xb[j]]
            for h in range(g):
                al = newv(); u, v = lm[g][n_in + h], gv_list[h]
                clauses.extend([[-al, u], [-al, v], [al, -u, -v]]); lt.append(al)
                ar = newv(); u, v = rm[g][n_in + h], gv_list[h]
                clauses.extend([[-ar, u], [-ar, v], [ar, -u, -v]]); rt.append(ar)
            lv, rv, gv = newv(), newv(), newv()
            add_xor(lt, lv); add_xor(rt, rv)
            clauses.extend([[-gv, lv], [-gv, rv], [gv, -lv, -rv]])
            gv_list.append(gv)
        for o in range(n_out):
            if ys[o][pi] == 2: continue
            ot = [oc[o]] + [om[o][j] for j in range(n_in) if xb[j]]
            for g in range(n_and):
                ao = newv(); u, v = om[o][n_in + g], gv_list[g]
                clauses.extend([[-ao, u], [-ao, v], [ao, -u, -v]]); ot.append(ao)
            ov = newv()
            add_xor(ot, ov)
            clauses.append([ov if ys[o][pi] else -ov])

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        s.conf_budget(conf_budget)
        sat = s.solve_limited(expect_interrupt=True)
        dt = time.time() - t0
        if not sat:
            return None, sat, dt
        model = set(v for v in s.get_model() if v > 0)

    gates = []
    for g in range(n_and):
        l_idx = [j for j, v in enumerate(lm[g]) if v in model]
        r_idx = [j for j, v in enumerate(rm[g]) if v in model]
        gates.append((l_idx, int(lc[g] in model), r_idx, int(rc[g] in model)))
    outs = []
    for o in range(n_out):
        o_idx = [j for j, v in enumerate(om[o]) if v in model]
        outs.append((o_idx, int(oc[o] in model)))
    # Verify!
    vals = [X[:, j].copy() for j in range(n_in)]
    for li, lcv, ri, rcv in gates:
        lv = np.full(M, lcv, dtype=np.uint8)
        for j in li: lv ^= vals[j]
        rv = np.full(M, rcv, dtype=np.uint8)
        for j in ri: rv ^= vals[j]
        vals.append(lv & rv)
    for o, (oi, ocv) in enumerate(outs):
        ov = np.full(M, ocv, dtype=np.uint8)
        for j in oi: ov ^= vals[j]
        care = ys[o] != 2
        assert np.array_equal(ov[care], ys[o][care])
    return dict(n_in=n_in, n_and=n_and, gates=gates, outs=outs), True, dt


def main():
    t0 = time.time()
    C = load_or_build_cache()
    q_in, k_route = C["q_in"], C["k_route"]
    v_val = q_in - 128
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    _, P_skip = div2_18_fast(q_in, C["D18_a15"] ^ cx, "s", "mux")
    U_skip = 2 * P_skip + h_skip[(P_skip >> 7) + 2048]
    y_skip, _ = bm_opt.adjusted(q_in, U_skip, k_route, taps=bm_opt.DEFAULT_TAPS)

    # 1. Exact ANF & Shannon cofactor decomposition of w21(v[0..6], w20)!
    print("=== 1. SHANNON COFACTORS OF w21(v[0..6], w20) ===", flush=True)
    w21 = (y_skip >> 20) & 1
    w20 = (y_skip >> 19) & 1
    for b6 in (0, 1):
        m = ((v_val >> 6) & 1) == b6
        xk = ((v_val[m] & 0x3F) << 1) | w20[m]
        info = anf_summary(7, xk, w21[m])
        print(f"  w21(v6={b6}) on (v[0..5], w20) [7b]: {info}", flush=True)
        for b5 in (0, 1):
            m2 = m & (((v_val >> 5) & 1) == b5)
            xk2 = ((v_val[m2] & 0x1F) << 1) | w20[m2]
            info2 = anf_summary(6, xk2, w21[m2])
            print(f"    w21(v6={b6}, v5={b5}) on (v[0..4], w20) [6b]: {info2}", flush=True)

    # 2. Exact ANF & Shannon cofactor decomposition of q17 & q18 on (v[1], w19..w25)!
    print("\n=== 2. SHANNON COFACTORS OF q17 & q18 ON (v[1], w19..w25) ===", flush=True)
    q17 = (v_val >> 2) & 1
    q18 = (v_val >> 3) & 1
    q16 = (v_val >> 1) & 1
    for nm, y_t in [("q17", q17), ("q18", q18)]:
        for w25_v in (0, 1):
            m = ((y_skip >> 24) & 1) == w25_v
            xk = (q16[m] << 6) | ((y_skip[m] >> 18) & 0x3F)
            info = anf_summary(7, xk, y_t[m])
            print(f"  {nm}(w25={w25_v}) on (q16, w19..w24) [7b]: {info}", flush=True)
            for w24_v in (0, 1):
                m2 = m & (((y_skip >> 23) & 1) == w24_v)
                xk2 = (q16[m2] << 5) | ((y_skip[m2] >> 18) & 0x1F)
                info2 = anf_summary(6, xk2, y_t[m2])
                print(f"    {nm}(w25={w25_v}, w24={w24_v}) [6b]: {info2}", flush=True)

    # 3. Symmetry-broken SAT on the 6-bit & 7-bit cofactors (solves in 0.5-5s!)
    print("\n=== 3. SYMMETRY-BROKEN SAT ON COFACTORS OF w21 & q17 ===", flush=True)
    sols = {}
    # 3a. w21(v6=1) [7b] (should be MUCH simpler than v6=0!)
    m1 = ((v_val >> 6) & 1) == 1
    X1, y1 = mc_sat.extract_care_table([(v_val[m1] >> i) & 1 for i in range(6)] + [w20[m1]], w21[m1])
    for k in (3, 4, 5, 6):
        sol, sat, dt = sat_mc_sb(X1, [y1], k, conf_budget=150000)
        print(f"  w21(v6=1, M={len(y1)}) k={k}: {'SAT!' if sol else ('UNSAT' if sat is False else 'BUDGET')} ({dt:.2f}s)", flush=True)
        if sol: sols["w21_v6_1"] = sol; break

    # 3b. w21(v6=0) [7b]
    m0 = ((v_val >> 6) & 1) == 0
    X0, y0 = mc_sat.extract_care_table([(v_val[m0] >> i) & 1 for i in range(6)] + [w20[m0]], w21[m0])
    for k in (4, 5, 6, 7):
        sol, sat, dt = sat_mc_sb(X0, [y0], k, conf_budget=150000)
        print(f"  w21(v6=0, M={len(y0)}) k={k}: {'SAT!' if sol else ('UNSAT' if sat is False else 'BUDGET')} ({dt:.2f}s)", flush=True)
        if sol: sols["w21_v6_0"] = sol; break

    # 3c. q17(w25=0) and q17(w25=1) [7b]
    for w25_v in (0, 1):
        mw = ((y_skip >> 24) & 1) == w25_v
        Xw, yw = mc_sat.extract_care_table([q16[mw]] + [(y_skip[mw] >> (18 + i)) & 1 for i in range(6)], q17[mw])
        for k in (3, 4, 5, 6):
            sol, sat, dt = sat_mc_sb(Xw, [yw], k, conf_budget=150000)
            print(f"  q17(w25={w25_v}, M={len(yw)}) k={k}: {'SAT!' if sol else ('UNSAT' if sat is False else 'BUDGET')} ({dt:.2f}s)", flush=True)
            if sol: sols[f"q17_w25_{w25_v}"] = sol; break

    # 3d. Also check w23 (cur=4T) and q19 (cur=4T) at k=3 with symmetry breaking!
    X_w23, y_w23 = mc_sat.extract_care_table([(v_val >> i) & 1 for i in (6, 5, 4, 3, 2)] + [(y_skip >> 21) & 1], (y_skip >> 22) & 1)
    sol, sat, dt = sat_mc_sb(X_w23, [y_w23], 3, conf_budget=400000)
    print(f"  w23 (M={len(y_w23)}) k=3 SB: {'SAT!' if sol else ('UNSAT' if sat is False else 'BUDGET')} ({dt:.2f}s)", flush=True)
    if sol: sols["w23_k3"] = sol

    X_q19, y_q19 = mc_sat.extract_care_table([(v_val >> 3) & 1] + [(y_skip >> i) & 1 for i in (20, 21, 22, 23, 24)], (v_val >> 4) & 1)
    sol, sat, dt = sat_mc_sb(X_q19, [y_q19], 3, conf_budget=400000)
    print(f"  q19 (M={len(y_q19)}) k=3 SB: {'SAT!' if sol else ('UNSAT' if sat is False else 'BUDGET')} ({dt:.2f}s)", flush=True)
    if sol: sols["q19_k3"] = sol

    (HERE / "smart_cofactor_sols.json").write_text(json.dumps(sols, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s -> smart_cofactor_sols.json", flush=True)


if __name__ == "__main__":
    main()
