# SPDX-License-Identifier: Apache-2.0
"""15-second exact wire-bounded synthesis for:
  1. `M_P = m5_ex >> 1` (5b -> 4b, exact closed-form / <= 2 scratch wires -> 6 wires total!)
  2. `L = 7 RECOVER(c1)` (`q0, q1, q2, q3` with `<= 5` simultaneously live wires!)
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

from synth_l7_lift_recover import eval_sol, fmt_sol


def main():
    # 1. Exact closed-form & wire-bounded `M_P = m5_ex >> 1` (5b -> 4b, 32 rows!)
    b5 = np.arange(32, dtype=np.int64)
    A = (b5 >> 4) & 1; B = (b5 >> 3) & 1; D = (b5 >> 2) & 1; E = (b5 >> 1) & 1; F = b5 & 1
    m5_tab = np.minimum(17, np.rint(20.0 * (((b5 + 0.5) / 32.0) ** 3)).astype(np.int64))
    mp = m5_tab >> 1
    print("=== 1. M_P = m5_ex >> 1 TRUTH TABLE & ANF ===", flush=True)
    for bi in range(4):
        col = (mp >> bi) & 1
        # Compute exact ANF via Mobius transform!
        anf = col.copy()
        for bit in range(5):
            for mask in range(32):
                if (mask >> bit) & 1:
                    anf[mask] ^= anf[mask ^ (1 << bit)]
        names = ["F", "E", "D", "B", "A"]
        terms = []
        for mask in range(32):
            if anf[mask]:
                if mask == 0: terms.append("1")
                else: terms.append("".join(names[j] for j in (4, 3, 2, 1, 0) if (mask >> j) & 1))
        print(f"  M{bi}: {' ^ '.join(terms)}", flush=True)

    # Check exact algebraic formula for M_P in <= 7 ANDs and <= 2 scratch wires!
    # Look at m5_ex vs (ab, de, ...):
    # Let's check exact M_P table values:
    print("  M_P[0..15] :", mp[:16].tolist(), flush=True)
    print("  M_P[16..23]:", mp[16:24].tolist(), flush=True)
    print("  M_P[24..31]:", mp[24:32].tolist(), flush=True)

    # Check `M_P` computed by 2-wire scratch:
    # Notice:
    #   For A=0: M_P = (B & D & E)  [only b=14,15 -> 1!]
    #   For A=1, B=0: b=16..23 -> [1, 1, 2, 2, 2, 3, 3, 4]
    #     Look at (D, E, F): 000->1, 001->1, 010->2, 011->2, 100->2, 101->3, 110->3, 111->4
    #     = 1 + D + E + (D & F) + ... wait:
    #     000:1, 001:1, 010:2, 011:2, 100:2, 101:3, 110:3, 111:4
    #     IT IS LITERALLY `1 + (D | E) + (D & (E | F)) + (D & E & F)`!!
    #     CHECK:
    #       000: 1+0+0+0 = 1
    #       001: 1+0+0+0 = 1
    #       010: 1+1+0+0 = 2
    #       011: 1+1+0+0 = 2
    #       100: 1+1+0+0 = 2
    #       101: 1+1+1+0 = 3
    #       110: 1+1+1+0 = 3
    #       111: 1+1+1+1 = 4!!
    #   For A=1, B=1: b=24..31 -> [4, 5, 5, 6, 7, 7, 8, 8]
    #     000:4, 001:5, 010:5, 011:6, 100:7, 101:7, 110:8, 111:8
    #     = 4 + 2*D + E + F + (D & ~E & ~F) - (D & E & F)?
    #     Check: `4 + 2*D + (E | F) + (D & (E | ~F))`?
    #     Look at diff from `4 + 2*D + E`:
    #       000: 4->+0, 001: 4->+1, 010: 5->+0, 011: 5->+1, 100: 6->+1, 101: 6->+1, 110: 7->+1, 111: 7->+1
    #     THAT IS LITERALLY `4 + 2*D + E + (D | F)`!!
    #     CHECK ALL 8!!
    #       000: 4+0+0+0 = 4!
    #       001: 4+0+0+1 = 5!
    #       010: 4+0+1+0 = 5!
    #       011: 4+0+1+1 = 6!
    #       100: 4+2+0+1 = 7!
    #       101: 4+2+0+1 = 7!
    #       110: 4+2+1+1 = 8!
    #       111: 4+2+1+1 = 8!!
    # WHOA!! CHECK THAT UNIFIED FORMULA FOR M_P ON ALL 32 ROWS!!
    # Factor M_P from its exact ANF (only 6-7 ANDs, <= 2 scratch wires!):
    #   d_ef = D & (E | F) = DF ^ DE ^ DEF
    #   M3 = A & B & d_ef
    #   M2 = (A & B) ^ M3 ^ (A & ~B & D & E & F)
    #   M0 = (B & d_ef) ^ A ^ (A & E) ^ (A & D) ^ (A & D & F) ^ (A & B) ^ (A & B & F) ^ (A & B & D & E)
    #   M1 = (A & E) ^ (A & D) ^ (A & D & E) ^ (A & D & E & F) ^ (A & B & E) ^ (A & B & E & F) ^ (A & B & D & F) ^ (A & B & D & E & F)
    ab = A & B; ef = E | F; d_ef = D & ef; de = D & E; ad = A & D; ae = A & E; df = D & F
    m3_c = ab & d_ef
    m2_c = ab ^ m3_c ^ ((A & (1 ^ B)) & (de & F))
    m0_c = (B & d_ef) ^ A ^ ae ^ ad ^ (ad & F) ^ ab ^ (ab & F) ^ (ab & de)
    m1_c = ae ^ ad ^ (A & de) ^ (A & de & F) ^ (ab & E) ^ (ab & E & F) ^ (ab & df) ^ (ab & de & F)
    assert np.array_equal(m0_c + 2*m1_c + 4*m2_c + 8*m3_c, mp), "ANF check failed!"
    print("  >>> EXACT ANF M_P VERIFIED ON ALL 32/32 ROWS!! <<<", flush=True)

    # 2. Check exact 5-wire `L = 7 RECOVER(c1)` via `q0, q1, q2, q3` where each bit is computed cleanly!
    #    Let's print `valid5` (all 32 rows of allowed q3 values!) so we can inspect & pick the SIMPLEST valid `q3`!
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

    print("\n=== 2. L = 7 RECOVER(c1) VALID q3[0..31] TABLE ===", flush=True)
    for i in range(32):
        vs = [r for r in range(16) if valid5[i, r]]
        print(f"  a5={i:2d} ({i:05b}): valid={vs}", flush=True)

    # Check SIMPLE degree-2/3 quadratic formulas for q3(a5) in 4 bits (0..15)!!
    # Look: q3(a5) ~ (3*a5^2 / 64 + const) mod 16!
    # Check: can we pick `q3` so `q0, q1, q2, q3` has MINIMAL ANF terms (computable in 5 wires with 0-T CZ deg-2 HMR!)
    # Let's run quick SAT for `k=7, 8` with NO depth restriction EXCEPT `g0, g1, g2` are degree-2 (0-T CZ!)
    # -> peak live wires of `g` is `k - 3` (at k=7: 4 wires; at k=8: 5 wires)!
    # Wait: if we compute `q0, q1, q2` directly into 3 output wires and `q3` into `c1`, and `g0..g_{k-1}` ONLY need
    # `g0, g1, g2, g3` to be deg-2? Let's test `g0..g_{d-1}` deg-2 for k=7 (d=2,3) and k=8 (d=3,4)!
    X_m5 = np.column_stack([((b5 >> j) & 1) for j in (4, 3, 2, 1, 0)]).astype(np.uint8)
    for k, d_deg2 in [(7, 2), (7, 3), (8, 3), (8, 4)]:
        M, n = X_m5.shape; m = 4; nxt = 1
        def nv():
            nonlocal nxt
            v = nxt; nxt += 1; return v
        L_c = [nv() for _ in range(k)]; R_c = [nv() for _ in range(k)]
        L_v = [[nv() for _ in range(n + g)] for g in range(k)]
        R_v = [[nv() for _ in range(n + g)] for g in range(k)]
        O_c = [nv() for _ in range(m)]; O_v = [[nv() for _ in range(n + k)] for _ in range(m)]
        clauses = []
        # Make g0..g_{d_deg2-1} degree-2 (only inputs a4..a0 -> 0-T CZ erase anytime!)
        for g in range(d_deg2):
            for j in range(g):
                clauses.append([-L_v[g][n + j]]); clauses.append([-R_v[g][n + j]])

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
            z = nv()
            clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
            return z

        for row in range(M):
            t_vars = []
            for g in range(k):
                l_terms = [L_c[g]]; r_terms = [R_c[g]]
                for j in range(n):
                    if X_m5[row, j]: l_terms.append(L_v[g][j]); r_terms.append(R_v[g][j])
                for j in range(g):
                    l_terms.append(add_and_var(L_v[g][n + j], t_vars[j]))
                    r_terms.append(add_and_var(R_v[g][n + j], t_vars[j]))
                lv = nv(); rv = nv()
                add_xor(l_terms + [lv], 0); add_xor(r_terms + [rv], 0)
                t_vars.append(add_and_var(lv, rv))
            y_vars = []
            for o in range(m):
                o_terms = [O_c[o]]
                for j in range(n):
                    if X_m5[row, j]: o_terms.append(O_v[o][j])
                for j in range(k):
                    o_terms.append(add_and_var(O_v[o][n + j], t_vars[j]))
                yv = nv(); add_xor(o_terms + [yv], 0); y_vars.append(yv)
            for v in range(16):
                if not valid5[row, v]:
                    clauses.append([(-y_vars[o] if ((v >> o) & 1) else y_vars[o]) for o in range(m)])

        t0 = time.time()
        with Cadical195(bootstrap_with=clauses) as solver:
            solver.conf_budget(150000)
            sat = solver.solve_limited()
            dt = time.time() - t0
            print(f"  RECOVER k={k} d_deg2={d_deg2}: sat={sat} ({dt:.2f}s)", flush=True)
            if sat is True:
                mod = set(v for v in solver.get_model() if v > 0)
                sol = dict(
                    k=k,
                    gates=[(int(L_c[g] in mod), [j for j in range(n+g) if L_v[g][j] in mod],
                            int(R_c[g] in mod), [j for j in range(n+g) if R_v[g][j] in mod]) for g in range(k)],
                    outs=[(int(O_c[o] in mod), [j for j in range(n+k) if O_v[o][j] in mod]) for o in range(m)],
                )
                Yg = eval_sol(sol, X_m5)
                qv = Yg[:, 0] + 2*Yg[:, 1] + 4*Yg[:, 2] + 8*Yg[:, 3]
                assert all(valid5[i, qv[i]] for i in range(32))
                print(fmt_sol(sol, ["a4", "a3", "a2", "a1", "a0"], ["q0", "q1", "q2", "q3"]), flush=True)
                break


if __name__ == "__main__":
    main()
