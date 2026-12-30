# SPDX-License-Identifier: Apache-2.0
"""Fix the DIV1_lin ext/rounding bug (exact DIV2-style p-schedule!) and check 3.13M accuracy of DIV1_lin on m=8, 7, 9."""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import load_reference, norm_root_m, main_m, _wrap, MAX_X
from phase1_clean_sweep import observable_std
from phase1_m8_sweep_v2 import solve_lp_exact, relaxed_best_w
from test_div1_lin_m8 import h_taylor_exact
from test_div1_lin_nowrap import div2_scaled, price_div1_lin_nowrap


def div1_lin_exact(Q, delta, m, F1=4, rows=16):
    """Exact DIV2-style linear division of delta by d = 2*Q+1:
    - Exact wires r[-1 .. -(F1-1)] allocated as zeros while t >= -(F1-1)
    - At t == -F1:     p = -(F1-1), cin = s[j]
    - At t == -F1 - 1: p = -(F1-1), cin = dig_d(-F1) = v[0]
    - At t <= -F1 - 2: allocate r[-F1] with exact ext = s[j_prev] ^ v[0], p = -F1, cin = mux(s[j]==1, dig(-F1-1), dig(-F1-2))!
    EXACT same rounding recurrence as DIV2 (which has 0 wraps!) shifted down by (F1 - 1)!
    """
    d_bits = 22 - m
    t0 = 20 - 2 * m  # m=8 -> 4 (j=1 tests 8*d); m=7 -> 6; m=9 -> 2
    d = 2 * Q + 1

    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps_by_j = {}
    p_cut = -(F1 - 1)  # exact down to -(F1-1); last wire -F1 enters 2 rows later!

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t
            cin = 0
            ext = 0
        elif t == p_cut - 1:
            p = p_cut
            cin = s[j]
            ext = 0
        elif t == p_cut - 2:
            p = p_cut
            cin = (d >> (p_cut - 1 - t)) & 1  # == d[1] == Q[0]
            ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps_by_j[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    sh_ex = (5 + m) - (rows - t0)
    return s, D, wraps_by_j, sh_ex


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    for m, opts in [
        (8, [(16, 4), (16, 5), (17, 4), (17, 5), (17, 6)]),
        (7, [(17, 4), (17, 5), (18, 5), (18, 6)]),
        (9, [(15, 4), (15, 5), (16, 4), (16, 5)]),
    ]:
        k, n, q, dl = norm_root_m(x, m)
        print(f"\n=== m = {m} (EXACT DIV2-STYLE DIV1_lin) ===", flush=True)
        for rows, F1 in opts:
            _, D, w1, sh_ex = div1_lin_exact(q, dl, m, F1=F1, rows=rows)
            D_bits = rows + 1
            _, P, w2 = div2_scaled(q, D, m, D_bits, sh_ex, F2=1)
            f_c, r_c = price_div1_lin_nowrap(m, F1, rows, Q=36)
            print(f"  rows={rows} (D={D_bits}b, sh={sh_ex}) F1={F1} (~{f_c+r_c:.1f}T): w1={w1} w2={w2}", flush=True)
            if w1 or w2:
                continue
            for L in ([8, 9] if m == 8 else [7, 8]):
                P_bits = 26 - m
                B = P_bits - L
                h = h_taylor_exact(m, L)
                T = P >> L
                hv = h[T + (1 << (B - 1))]
                u = 2 * P + hv
                u_lim = 1 << P_bits
                u_over = int(np.sum((u[3:] < -u_lim) | (u[3:] >= u_lim)))
                if u_over > 0:
                    hv = np.where(u >= u_lim, hv - 4, hv)
                    u = 2 * P + hv
                hP = hv >> 1
                C_val = ((P & ((1 << L) - 1)) + hP) >> L
                y0, _, w_bm = main_m(q, u, m, mux_stop=3)
                y_bad = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
                if w_bm or y_bad:
                    print(f"    L={L}: w_bm={w_bm} y_bad={y_bad} uo={u_over}", flush=True)
                    continue
                w0 = observable_std(y0, k)
                m33, ch33, _, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=4)
                y1, _, _ = main_m(q, u ^ 1, m, mux_stop=3)
                wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
                m33r, ch33r, _, _ = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=4)
                m32r, ch32r, _, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=4) if m33r > 0 else (-1, 999.0, -1, None)
                tag = "WIN!" if m33r > 0 else "FAIL"
                print(
                    f"    {tag} L={L} uo={u_over} hP=[{int(hP[3:].min()):3d},{int(hP[3:].max()):3d}] C=[{int(C_val[3:].min())},{int(C_val[3:].max())}] | "
                    f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) | REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
                    flush=True,
                )

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
