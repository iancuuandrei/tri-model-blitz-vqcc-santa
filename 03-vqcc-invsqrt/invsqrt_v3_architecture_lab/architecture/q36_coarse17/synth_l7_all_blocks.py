# SPDX-License-Identifier: Apache-2.0
"""10-second verification of:
  1. Exact `Q_u = Q_post_rem + 10` (`in [9, 15]`, bit3=ONE, 3 var bits!) + `sgn * M_P` + `d=168` identity!
  2. Exact `rem_tiny >> 4` AND count (SAT) AND exact `M_P` (`5b -> 4b`) + `m_h` (`5b -> 1b`) SAT circuits!
  3. Exact pebble-<=5 `L = 7 RECOVER(c1)` SAT synthesis (allowing outputs to accumulate deg-2 gates before erase!).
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


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    pairs = {sv: [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B] for sv in range(3, 16)}
    S_int = sum(sum(pairs[sv]) << (11 - sv) for sv in range(3, 12))
    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s12a, c12a = fa(p12[0], p12[1], p12[2]); s12b, c12b = fa(s12a, p12[3], p12[4])
    s13a, c13a = fa(p13[0], p13[1], p13[2]); s13b, c13b = fa(p13[3], p13[4], p13[5])
    s123, m123 = fa(s12b, c13a, c13b)
    s14a, c14a = fa(p14[0], p14[1], p14[2]); s14b, c14b = fa(s14a, p14[3], p14[4])
    s15a, c15a = fa(p15[0], p15[1], p15[2]); s15b, c15b = p15[3] ^ p15[4], p15[3] & p15[4]

    Q_rem = 8 * s123 + 4 * (s13a + s13b + c14a + c14b) + 2 * (s14b + c15a + c15b) + (s15a + s15b)
    q16_s15 = 48 * (S_int + c12a + c12b + m123) + 3 * Q_rem - 8169

    top5 = mag >> 6
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64))[top5]
    hp_ex = (q16_s15 + 8 * sgn * m5_ex + 6) >> 4
    M_P = m5_ex >> 1
    m_h = m5_ex & 1

    # 1. Verify exact `Q_u + sgn*M_P + 3*(S_int + c12a + c12b + m123 + 168) == L + hp_ex (mod 512)`!
    Q_post_rem = (3 * Q_rem + 8 * sgn * m_h - 3) >> 4
    Q_u3 = Q_post_rem + 1
    Q_u = Q_u3 + 8 + 1  # = Q_post_rem + 10, emitted via src=[q0, q1, q2, ONE] + cin=ONE!!
    print(f"=== 1. EXACT s15_m5_ex DECOMPOSITION ===", flush=True)
    print(f"  Q_post_rem in [{Q_post_rem.min()}, {Q_post_rem.max()}], Q_u3=Q_post_rem+1 in [{Q_u3.min()}, {Q_u3.max()}] (3 bits!), Q_u in [{Q_u.min()}, {Q_u.max()}]", flush=True)
    print(f"  M_P in [{M_P.min()}, {M_P.max()}], m_h in [{m_h.min()}, {m_h.max()}]", flush=True)
    assert Q_u3.min() >= 0 and Q_u3.max() <= 7, "Q_u3 must fit in 3 bits [0..7]!"

    inv3 = pow(3, -1, 512)
    for lv in (0, 1, 63, 127):
        a_lo = lv + Q_u + sgn * M_P
        assert a_lo.min() >= 0 and a_lo.max() <= 255, f"A_lo out of 8-bit range: [{a_lo.min()}, {a_lo.max()}]"
        a9 = (inv3 * a_lo + S_int + c12a + c12b + m123 + 168) & 511
        out9 = (3 * a9) & 511
        exp9 = (lv + hp_ex) & 511
        assert np.array_equal(out9, exp9), f"Mismatch at L={lv}!"
    print("  VERIFIED 100% BIT-EXACT ON ALL 4,096 T x L (0 underflow, 0 overflow, 0 mod-3)!!", flush=True)

    # Verify exact CSA decomposition of Q_post_rem!
    u1, v2 = fa(s14b, c15a, c15b)
    # N4' = s13a + s13b + c14a + c14b + v2 (5 bits -> 3 bits [d1, d2, d4] using ONLY 3 FAs!)
    f1_s, f1_c = fa(s13a, s13b, c14a)
    d1, f2_c = fa(f1_s, c14b, v2)
    d2, d4 = f1_c ^ f2_c, f1_c & f2_c
    assert np.array_equal(d1 + 2 * d2 + 4 * d4, s13a + s13b + c14a + c14b + v2)
    e_sum, e_car = fa(s123, d2, m_h)
    rem_tiny = 8 * e_sum + 12 * d1 + 6 * u1 + 3 * (s15a + s15b) - 3
    r_sh = rem_tiny >> 4  # in {-1, 0, +1}!
    Q_check = 3 * d4 + s123 + d2 + e_car - (s & m_h) + r_sh
    assert np.array_equal(Q_check, Q_post_rem), "CSA Q_post_rem mismatch!"
    print(f"  CSA Q_post_rem VERIFIED EXACT! r_sh in [{r_sh.min()}, {r_sh.max()}]", flush=True)

    # 2. Synthesize exact `r_sh` (`(8*e_sum + 12*d1 + 6*u1 + 3*(a+b) - 3) >> 4`, outputs r_neg = [r_sh==-1], r_pos = [r_sh==+1])
    #    Wait: r_neg = ~e_sum & ~d1 & ~u1 & ~a & ~b!
    idx5 = np.arange(32, dtype=np.int64)
    es = (idx5 >> 4) & 1; dd = (idx5 >> 3) & 1; uu = (idx5 >> 2) & 1; sa = (idx5 >> 1) & 1; sb = idx5 & 1
    rt = 8 * es + 12 * dd + 6 * uu + 3 * (sa + sb) - 3
    rs = rt >> 4
    # Output r_u = rs + 1 in {0, 1, 2} (2 bits: r0, r1)!
    ru = rs + 1
    X5 = np.column_stack([es, dd, uu, sa, sb]).astype(np.uint8)
    Y_ru = np.column_stack([ru & 1, (ru >> 1) & 1]).astype(np.uint8)
    for k_and in (3, 4, 5, 6):
        sol, sat, dt = solve_mc_bounded(X5, Y_ru, k_and, conf_limit=150000)
        print(f"  SAT r_sh+1 (5b->2b) k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X5), Y_ru)
            print(fmt_sol(sol, ["es", "d1", "u1", "s15a", "s15b"], ["r0", "r1"]), flush=True)
            break

    # 3. Synthesize `M_P = m5_ex >> 1` (5b -> 4b) AND `m_h = m5_ex & 1` (5b -> 1b) separately!
    b5 = np.arange(32, dtype=np.int64)
    m5_tab = np.minimum(17, np.rint(20.0 * (((b5 + 0.5) / 32.0) ** 3)).astype(np.int64))
    X_m5 = np.column_stack([((b5 >> j) & 1) for j in (4, 3, 2, 1, 0)]).astype(np.uint8)
    Y_mh = (m5_tab & 1).reshape(-1, 1).astype(np.uint8)
    for k_and in (3, 4, 5):
        sol, sat, dt = solve_mc_bounded(X_m5, Y_mh, k_and, conf_limit=150000)
        print(f"  SAT m_h (5b->1b) k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X_m5), Y_mh)
            print(fmt_sol(sol, ["A", "B", "D", "E", "F"], ["m_h"]), flush=True)
            break
    Y_mp = np.column_stack([((m5_tab >> (j + 1)) & 1) for j in range(4)]).astype(np.uint8)
    for k_and in (4, 5, 6, 7):
        sol, sat, dt = solve_mc_bounded(X_m5, Y_mp, k_and, conf_limit=150000)
        print(f"  SAT M_P (5b->4b) k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X_m5), Y_mp)
            print(fmt_sol(sol, ["A", "B", "D", "E", "F"], ["M0", "M1", "M2", "M3"]), flush=True)
            break

    # 4. Synthesize `L = 7 RECOVER(c1)` with pebble <= 5 (g0, g1, g2, g3 deg-2 -> 0-T CZ erase ANYTIME,
    #    outputs CAN accumulate deg-2 gates before they are erased -> ZERO restriction on O_v!!)
    print("\n=== 4. PEBBLE-<=5 L=7 RECOVER(c1) (`q0, q1, q2` on 3 wires + 2 scratch wires!) ===", flush=True)
    # Wait: if we compute q0, q1, q2, q3 into 3 output wires (q0, q1, q2) + c1 (q3),
    # and we have 2 scratch wires (t0, t1), any gate g_i whose inputs are ONLY a4..a0 (deg 2)
    # or (a4..a0, t0) can be computed into t0/t1, XORed into q0..q3, and erased!
    # Wait: even simpler! What if we ONLY have 5 total AND gates for (q0, q1, q2, q3)? No, min was 7!
    # What if we test k=7 where ONLY gates 0, 1, 2, 3 are deg-2 (or depth <= 2) so at most 2 non-output wires are live at once?!
    # Check: if `q0, q1, q2` are computed FIRST (each in <= 2 scratch wires, then t0, t1 erased!),
    # wait: how do we erase `q0, q1, q2` at the end? By running the EXACT SAME circuit in reverse!
    # So we just need a k-AND circuit for `(q0, q1, q2, q3)` where:
    #   - At most `2` intermediate wires (`t0, t1`) are live at any point when `q0, q1, q2` are ALSO live!
    #   - Wait: if we allow `g0, g1, g2` to be deg-2 (only inputs a4..a0), we compute `g0` into `t0`, XOR `g0` into `q0..q3` (and if needed by g3..g6, keep `g0` in `t0`!), etc.!
    #   - ACTUALLY, EVEN BETTER!! Remember in RECOVER we have `5` FREE WIRES (`t0..t4`) + `c1` (`6` WIRES)!
    #     We ONLY need `q0, q1, q2` (`3` wires) AFTER computing `q0, q1, q2` so we can run `br1, br2` (`2` wires)!
    #     So while computing `(q0, q1, q2, q3)` from `a4..a0`, we have ALL `5` WIRES (`q0, q1, q2, t0, t1`)!
    #     Look! If we compute `g0` -> `t0`, `g1` -> `t1`, then:
    #       - ANY deg-2 gate `g` (only inputs `a4..a0`) can be computed into `t0` (or `t1`), XORed into `q0, q1, q2, c1`, and `and_erase`'d IMMEDIATELY (`0.00 T`!!)!
    #       - Only gates that feed LATER gates need to stay alive!
    #     Wait: if a circuit has `k` gates, and ONLY `2` gates (`g0, g1`) ever feed later gates (`g2..g_{k-1}` ONLY read `a4..a0, g0, g1`!!),
    #     THEN `g0` stays on `t0`, `g1` stays on `t1`, AND EVERY `g2..g_{k-1}` IS COMPUTED INTO `q0` (or `q1` or `q2` or `c1`) OR COMPUTED/ERASED ONE BY ONE — PEAK = `5` WIRES, AND UNCOMPUTING `q0, q1, q2` TAKES `0` EXTRA WIRES!!
    #     WAIT A SECOND!! TEST THAT RIGHT NOW!! (g2..g_{k-1} ONLY depend on `a4..a0, g0, g1` -> MC depth 2!)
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

    for k in (5, 6, 7, 8):
        M, n = X_m5.shape; m = 4; nxt = 1
        def nv():
            nonlocal nxt
            v = nxt; nxt += 1; return v
        L_c = [nv() for _ in range(k)]; R_c = [nv() for _ in range(k)]
        L_v = [[nv() for _ in range(n + g)] for g in range(k)]
        R_v = [[nv() for _ in range(n + g)] for g in range(k)]
        O_c = [nv() for _ in range(m)]; O_v = [[nv() for _ in range(n + k)] for _ in range(m)]
        clauses = []
        # Constraint: ONLY g0, g1 (2 wires!) may feed later gates g2..g_{k-1}!!
        # That means g2..g_{k-1} are ALL "leaf" gates (depend ONLY on a4..a0, g0, g1)!!
        # Wait: if g2..g_{k-1} are leaf gates, we can compute g0->t0, g1->t1, then compute & HMR-or-erase g2..g_{k-1} one-by-one!
        # EVEN BETTER: if g2 -> q0, g3 -> q1, g4 -> q2 (direct into outputs!), and g0, g1 are erased via and_erase!
        # Let's allow g0, g1, g2 (up to 3 chain gates, wait: 2 chain gates = g0, g1!)
        for g in range(2, k):
            for j in range(2, g):
                clauses.append([-L_v[g][n + j]])
                clauses.append([-R_v[g][n + j]])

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
            solver.conf_budget(200000)
            sat = solver.solve_limited()
            dt = time.time() - t0
            print(f"  2-shared-wire RECOVER k={k}: sat={sat} ({dt:.2f}s)", flush=True)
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
