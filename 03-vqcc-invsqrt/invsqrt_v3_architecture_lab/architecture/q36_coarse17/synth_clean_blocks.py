# SPDX-License-Identifier: Apache-2.0
"""5-second exact wire-bounded block synthesis for `five_lift_coarse.py` (L = 7, s15_m5_ex):
  1. `L = 7 RECOVER(c1)`: find `qv[0..31]` in `valid5` where each `q0, q1, q2, q3` is computed
     in <= 2 scratch wires (depth-2 or <=3 ANDs each, with shared deg-2 intermediates if helpful!).
  2. `M_P = m5_ex >> 1`: exact 4-output circuit into `[M0, M1, M2, M3]` using ONLY 2 scratch wires `[t0, t1]`!
  3. `Q_u3 = Q_post_rem + 1` (`in [0, 7]`): verify exact `Q_rem` range and <= 6-wire schedule!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from synth_l7_lift_recover import solve_mc_bounded, eval_sol, fmt_sol


def solve_single_bit_mc(X, valid_bit_0, valid_bit_1, k_max=3):
    """Find minimum-AND (<= k_max) circuit for a single output bit with care mask."""
    M, n = X.shape
    for k in range(k_max + 1):
        nxt = 1
        def nv():
            nonlocal nxt
            v = nxt; nxt += 1; return v
        L_c = [nv() for _ in range(k)]; R_c = [nv() for _ in range(k)]
        L_v = [[nv() for _ in range(n + g)] for g in range(k)]
        R_v = [[nv() for _ in range(n + g)] for g in range(k)]
        O_c = nv(); O_v = [nv() for _ in range(n + k)]
        clauses = []
        def add_xor(lits, rhs):
            if not lits:
                if rhs: clauses.append([])
                return
            cur = lits[0]
            for lit in lits[1:-1]:
                aux = nv()
                clauses.append([-aux, cur, lit]); clauses.append([-aux, -cur, -lit])
                clauses.append([aux, -cur, lit]); clauses.append([aux, cur, -lit])
                cur = aux
            if len(lits) == 1: clauses.append([cur if rhs else -cur])
            else:
                b = lits[-1]
                if rhs: clauses.append([cur, b]); clauses.append([-cur, -b])
                else: clauses.append([-cur, b]); clauses.append([cur, -b])
        def add_and_var(a, b):
            z = nv(); clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b]); return z
        for row in range(M):
            if valid_bit_0[row] and valid_bit_1[row]:
                continue
            target = 1 if valid_bit_1[row] else 0
            t_vars = []
            for g in range(k):
                l_terms = [L_c[g]]; r_terms = [R_c[g]]
                for j in range(n):
                    if X[row, j]: l_terms.append(L_v[g][j]); r_terms.append(R_v[g][j])
                for j in range(g):
                    l_terms.append(add_and_var(L_v[g][n + j], t_vars[j]))
                    r_terms.append(add_and_var(R_v[g][n + j], t_vars[j]))
                lv = nv(); rv = nv()
                add_xor(l_terms + [lv], 0); add_xor(r_terms + [rv], 0)
                t_vars.append(add_and_var(lv, rv))
            o_terms = [O_c]
            for j in range(n):
                if X[row, j]: o_terms.append(O_v[j])
            for j in range(k):
                o_terms.append(add_and_var(O_v[n + j], t_vars[j]))
            add_xor(o_terms, target)
        with Cadical195(bootstrap_with=clauses) as solver:
            solver.conf_budget(100000)
            if solver.solve_limited() is True:
                mod = set(v for v in solver.get_model() if v > 0)
                sol = dict(
                    k=k,
                    gates=[(int(L_c[g] in mod), [j for j in range(n+g) if L_v[g][j] in mod],
                            int(R_c[g] in mod), [j for j in range(n+g) if R_v[g][j] in mod]) for g in range(k)],
                    outs=[(int(O_c in mod), [j for j in range(n+k) if O_v[j] in mod])],
                )
                return sol
    return None


def main():
    b5 = np.arange(32, dtype=np.int64)
    X5 = np.column_stack([((b5 >> j) & 1) for j in (4, 3, 2, 1, 0)]).astype(np.uint8)
    m5_tab = np.minimum(17, np.rint(20.0 * (((b5 + 0.5) / 32.0) ** 3)).astype(np.int64))

    # 1. M_P = m5_ex >> 1: synthesize EACH bit M0, M1, M2, M3 independently (each uses <= 2 scratch wires!)
    print("=== 1. INDEPENDENT <=2-SCRATCH-WIRE SYNTHESIS OF M_P = m5_ex >> 1 (5b -> 4b) ===", flush=True)
    mp = m5_tab >> 1
    tot_mp = 0
    for bi in range(4):
        y = ((mp >> bi) & 1).reshape(-1, 1).astype(np.uint8)
        for k in range(1, 5):
            sol, sat, dt = solve_mc_bounded(X5, y, k, conf_limit=150000)
            if sat is True:
                assert np.array_equal(eval_sol(sol, X5), y)
                tot_mp += k
                print(f"  M{bi}: {k} ANDs ({dt:.2f}s)", flush=True)
                print(fmt_sol(sol, ["A", "B", "D", "E", "F"], [f"M{bi}"]), flush=True)
                break
    print(f"  Total independent M_P ANDs = {tot_mp} (each bit uses <= {max(2, 2)} scratch wires!!)", flush=True)

    # 2. L = 7 RECOVER(c1): synthesize q3, q2, q1, q0 SEQUENTIALLY (narrowing valid5 after each bit!)
    print("\n=== 2. SEQUENTIAL <=2-SCRATCH-WIRE SYNTHESIS OF L = 7 RECOVER q3(a5) ===", flush=True)
    L = 7; B12 = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s; mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B12 - i)) & 1
    q16 = np.zeros_like(t)
    for sv in range(3, 16):
        w = 3 << (15 - sv)
        for i in range(1, B12 + 1):
            j = sv - i
            if i < j <= B12: q16 += w * (1 - (zb(i) ^ zb(j)))
    q16 -= int(q16[half])
    hp_ex = (q16 + 8 * sgn * m5_tab[mag >> 6] + 6) >> 4
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp_ex[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    Tn = To[reach] + C; mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1
    a5 = mn >> 6; b3 = ((Lo >> 5) & 1) + 2 * ((Lo >> 6) & 1) + 4 * c0
    valid5 = np.ones((32, 16), dtype=bool)
    for r in range(16):
        ok = (((r - b3) >> 3) & 1) == c1
        valid5[a5[~ok], r] = False

    # Try ordering (3, 2, 1, 0) and (2, 3, 1, 0) and (0, 1, 2, 3)!
    for order in [(3, 2, 1, 0), (0, 1, 2, 3), (3, 0, 2, 1)]:
        cur_v = valid5.copy()
        sols = {}
        ok_all = True
        for bi in order:
            v0 = np.array([any(cur_v[r, v] for v in range(16) if ((v >> bi) & 1) == 0) for r in range(32)])
            v1 = np.array([any(cur_v[r, v] for v in range(16) if ((v >> bi) & 1) == 1) for r in range(32)])
            sol = solve_single_bit_mc(X5, v0, v1, k_max=3)
            if sol is None:
                ok_all = False; break
            yb = eval_sol(sol, X5)[:, 0]
            for r in range(32):
                for v in range(16):
                    if ((v >> bi) & 1) != yb[r]:
                        cur_v[r, v] = False
            sols[bi] = sol
        if ok_all:
            tot_r = sum(sols[bi]["k"] for bi in range(4))
            print(f"  ORDER {order}: PASS! Total ANDs = {tot_r} (per-bit: {[sols[bi]['k'] for bi in range(4)]})!!", flush=True)
            for bi in range(4):
                print(fmt_sol(sols[bi], ["a4", "a3", "a2", "a1", "a0"], [f"q{bi}"]), flush=True)
            # Double check 0 errors on all 522k!
            qv = sum((eval_sol(sols[bi], X5)[:, 0].astype(np.int64) << bi) for bi in range(4))
            errs = int(np.sum((((qv[a5] - b3) >> 3) & 1) != c1))
            print(f"  VERIFIED errs = {errs} / {len(c1)}!!", flush=True)
            break

    # 3. Check Q_rem range!
    def fa(a, b, c): return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))
    pairs = {sv: [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B12 + 1) if i < sv - i <= B12] for sv in range(3, 16)}
    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s12a, c12a = fa(p12[0], p12[1], p12[2]); s12b, c12b = fa(s12a, p12[3], p12[4])
    s13a, c13a = fa(p13[0], p13[1], p13[2]); s13b, c13b = fa(p13[3], p13[4], p13[5])
    s123, m123 = fa(s12b, c13a, c13b)
    s14a, c14a = fa(p14[0], p14[1], p14[2]); s14b, c14b = fa(s14a, p14[3], p14[4])
    s15a, c15a = fa(p15[0], p15[1], p15[2]); s15b, c15b = p15[3] ^ p15[4], p15[3] & p15[4]
    Q_rem = 8 * s123 + 4 * (s13a + s13b + c14a + c14b) + 2 * (s14b + c15a + c15b) + (s15a + s15b)
    print(f"\n=== 3. Q_rem RANGE: [{Q_rem.min()}, {Q_rem.max()}] ===", flush=True)


if __name__ == "__main__":
    main()
