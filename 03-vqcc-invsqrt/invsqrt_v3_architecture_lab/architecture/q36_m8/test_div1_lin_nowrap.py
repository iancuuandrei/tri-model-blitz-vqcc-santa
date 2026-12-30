# SPDX-License-Identifier: Apache-2.0
"""Test zero-wrap DIV1_lin (delta/d with t0+1 so |delta/d| < 2^t0 strictly!) on m=8, 7, 9.
Checks exact Tape(36) cost AND exact 3,133,452-input LP margin (33 rot & 32 rot)."""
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
from exact_ledger_m7_m8_m9 import price_row


def div1_lin_nowrap(Q, delta, m, F1=4, rows=16, extra_top=True):
    """Exact non-restoring linear division of delta by d = 2*Q+1 with t0 = (20-2m) if extra_top else (19-2m).
    For m=8, extra_top=True: t0 = 4 (j=1 tests 8*d), |delta| <= 8*d+3 < 16*d -> ZERO WRAPS!
      - rows=16 -> 17-bit D = -(delta/d) * 2^12 (1 bit coarser than continued-root D)
      - rows=17 -> 18-bit D = -(delta/d) * 2^13 (EXACT same precision as continued-root D!)
    For m=9, extra_top=True: t0 = 2 (j=1 tests 2*d), |delta| <= 2*d < 4*d -> ZERO WRAPS!
    """
    d_bits = 22 - m
    t0 = (20 - 2 * m) if extra_top else (19 - 2 * m)
    d = 2 * Q + 1

    # With extra_top, allocate 1 sign copy bit so V starts in (d_bits + 1 + F1) bits!
    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= -F1:
            p = t
            cin = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if t == -F1 - 1:
                cin = s[j]
            elif t == -F1 - 2:
                cin = dig_d(-F1 - 1)
            else:
                cin = np.where(s[j] == 1, dig_d(-F1 - 1), dig_d(-F1 - 2))

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        # After j=1 (testing 2^(t0-1)*d): |V_next| < 2^(t0-1)*d < 2^(t0-1 + m+2) = 2^(20-m) = 2^(d_bits - 2)?
        # Check m=8: t0=4, j=1 tests 8*d < 2^13 -> |V_next| < 8*d < 2^13 -> fits in 14 bits!
        # Wait: wbits after row j is (d_bits + 1 - j) + F1!
        # Check m=8, d_bits=14: j=1 -> 14+F1, j=2 -> 13+F1, ..., j=16 -> -1+F1!
        wbits = (d_bits + (1 if extra_top else 0) - j) + F1
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((V_next < -lim) | (V_next >= lim)))
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    # Scaling of D: D ~ -(delta/d) * 2^(rows - t0)
    # Compare to continued root D_cr ~ -(delta/d) * 2^(5 + m):
    #   shift_extra = (5 + m) - (rows - t0)  (0 if same scale, +1 if D is half-scale!)
    shift_extra = (5 + m) - (rows - t0)
    return s, D, wraps, shift_extra


def div2_scaled(Q, D, m, D_bits, shift_extra, F2=1, mux_upto=None):
    """Exact DIV2 taking D of width D_bits representing -(delta/d)*2^(5+m - shift_extra)
    and outputting P (26-m bits) representing -(1/2)*epsilon * 2^26!
    P ~ (D / d) * 2^(m + 2 + shift_extra).
    Since |D| <= 8.006 * 2^(5+m-shift_extra) ... wait: |D/d| < 2^(23 - 2m - shift_extra)!
    So row 1 tests d * 2^(22 - 2m - shift_extra), i.e., t0 = 23 - 2*m - shift_extra!
    And rows = 25 - m (so P has 26 - m bits)!
    """
    rows = 25 - m
    t0 = 23 - 2 * m - shift_extra
    d = 2 * Q + 1
    if mux_upto is None:
        mux_upto = rows

    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0

    for j in range(1, rows + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if j <= t0 + 2 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if j <= mux_upto else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)

        ext = (z[t0 + 2] ^ (Q & 1)) if (F2 == 1 and j == t0 + 3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        # Top bit after row j: |V| < d * 2^t < 2^(m+2+t) -> wbits = (m + 3 + t) + F2?
        # Check m=8, D_bits=17, shift_extra=0: t0=7, j=1->t=6 -> m+3+t = 17! Exact!
        # Check m=8, D_bits=17, shift_extra=1: t0=6, j=1->t=5 -> m+3+t = 16!
        # Check m=8, D_bits=18, shift_extra=0: t0=7, j=1->t=6 -> m+3+t = 17 (D was 18b, |D|<2^16+100)!
        wbits = (m + 3 + t) + F2
        if j == 1:
            wbits = max(wbits, D_bits - 1 + F2)
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((V_next < -lim) | (V_next >= lim)))
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    P_bits = rows + 1
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps


def price_div1_lin_nowrap(m, F1, rows, Q=36):
    """Exact Tape(Q) cost of zero-wrap DIV1_lin (extra_top=True, 1 sign wire allocated at j=1)."""
    d_bits = 22 - m
    t0 = 20 - 2 * m
    # Live before DIV1: delta(22-m) + v(m) + F(4) + rare(1) + sign(1) = 28 -> 8 free fwd, 9 free rev
    C_base_fwd = Q - 28
    C_base_rev = Q - 27
    alloc_frac = 0
    tot_f = tot_r = 0.0
    for j in range(1, rows + 1):
        t = t0 - j
        if t < 0 and -t > alloc_frac and alloc_frac < F1:
            alloc_frac = -t
        C_fwd = C_base_fwd - alloc_frac
        C_rev = C_base_rev - alloc_frac
        p = max(t, -F1)
        # Window below sign bit: [p .. d_bits + 1 - j - 1] = [p .. d_bits - j], len = (d_bits + 1 - j) - p
        w_win = (d_bits + 1 - j) - p
        if j == 1:
            # j=1 top bit is copy of sign -> undo_first measures top (like DIV2 j=1)!
            f, r = w_win - 1, w_win - 3
        elif t >= -F1:
            f, r = price_row(w_win, C_rev, cin_is_wire=False, src0_one=True, C_fwd=C_fwd, tag="DIV1")
        elif t in (-F1 - 1, -F1 - 2):
            f, r = price_row(w_win, C_rev, cin_is_wire=True, src0_one=False, C_fwd=C_fwd, tag="DIV1")
        else:
            if w_win >= 2:
                f, r = price_row(w_win + 1, C_rev, cin_is_wire=True, src0_one=False, C_fwd=C_fwd, tag="DIV1")
            elif w_win == 1:
                f, r = 2.0, 2.0
            else:
                f, r = 0.0, 0.0
        tot_f += f; tot_r += r
    # Note: remaining fractional wires to erase in DIV1_LOW:
    # Sign bits end at bit (d_bits + 1 - rows) - 1? At j=rows, new sign is at bit (d_bits - rows).
    # For m=8, d_bits=14: rows=16 -> sign at -2 (wires -3..-F1 erased); rows=17 -> sign at -3 (wires -4..-F1 erased)!
    return tot_f, tot_r


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    print("=== EXACT ZERO-WRAP DIV1_lin (delta/d) COST & 3.13M ACCURACY ===", flush=True)
    for m, row_opts in [(8, [(16, 3), (16, 4), (17, 4), (17, 5)]), (7, [(17, 4), (18, 4), (18, 5)]), (9, [(15, 3), (15, 4), (16, 4)])]:
        k, n, q, dl = norm_root_m(x, m)
        print(f"\n--- m={m} ---", flush=True)
        for rows, F1 in row_opts:
            f_c, r_c = price_div1_lin_nowrap(m, F1, rows, Q=36)
            _, D, w1, sh_ex = div1_lin_nowrap(q, dl, m, F1=F1, rows=rows, extra_top=True)
            D_bits = rows + 1
            _, P, w2 = div2_scaled(q, D, m, D_bits, sh_ex, F2=1)
            print(f"  m={m} rows={rows} (D={D_bits}b, sh={sh_ex}) F1={F1}: DIV1_lin={f_c:.1f}+{r_c:.1f}={f_c+r_c:.1f} T | w1={w1} w2={w2} P=[{P.min()},{P.max()}]", flush=True)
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
