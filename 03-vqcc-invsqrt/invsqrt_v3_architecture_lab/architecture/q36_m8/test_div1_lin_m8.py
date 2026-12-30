# SPDX-License-Identifier: Apache-2.0
"""Test the DIV1_lin (linear delta/d division!) breakthrough for m=8 (and m=7, m=9):
1. Exact Tape(36) gate cost of DIV1_lin vs continued-root DIV1!
2. Exact 3,133,452-input numerical accuracy & LP margin (33 rot & 32 rot) for:
   - DIV1_lin (F1_lin = 3, 4, 5) + DIV2 (F2 = 1 mux/dm1) + Taylor f(p) = (3/2)p^2 + (5/2)p^3!
"""
from __future__ import annotations

import sys, time, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import load_reference, norm_root_m, div2_fast, main_m, _wrap, MAX_X
from phase1_clean_sweep import observable_std
from phase1_m8_sweep_v2 import solve_lp_exact, relaxed_best_w
from exact_ledger_m7_m8_m9 import price_row
import invsqrt_fc_narrow as NW


def div1_lin(Q, delta, m, F1=4, mux_upto=None, rows=None):
    """Exact non-restoring LINEAR division of `delta` (22-m bits) by `d = 2*Q + 1` (m+2 bits)!
    Produces D ~ -(delta / (2*d)) * 2^(23 - m)... wait: let's match exact D scaling!
    In continued-root DIV1:
      D ~ -(sqrt(n) - c0) * 2^15  (m=7: 18b, m=8: 17b, m=9: 16b).
    Since sqrt(n) - c0 ~ delta / (2*c0) = delta / (2^(10-m) * d):
      D_lin ~ -(delta / (2^(10-m) * d)) * 2^15 = -(delta / d) * 2^(5 + m)!
      Check:
        m=7: -(delta/d) * 2^12. Since |delta/d| <= 32, |D| <= 32*2^12 = 2^17 (18 bits)!
             t0 = 5 (j=1 tests d*2^4 = 16*d). rows = 17 -> LSB = d * 2^(5-17) = d * 2^-12!
        m=8: -(delta/d) * 2^13. Since |delta/d| <= 8.0, |D| <= 8*2^13 = 2^16 (17 bits)!
             t0 = 3 (j=1 tests d*2^2 = 4*d)! rows = 16 -> LSB = d * 2^(3-16) = d * 2^-13!
             Wait: check |delta| at j=1! If |delta| = 8*d (at q=511, delta=8184=8*1023),
             after j=1 (subtract 4*d), rem = 4*d, which is < 4*d? NO! 4*d = 4092 < 2^12 = 4096!
             Check bit width after j=1: delta is 14b ([-8192, 8191]). After j=1, |rem| <= 4092 < 2^12 (13 bits)!
        m=9: -(delta/d) * 2^14. Since |delta/d| <= 2.0, |D| <= 2*2^14 = 2^15 (16 bits)!
             t0 = 1 (j=1 tests d*2^0 = d)! rows = 15 -> LSB = d * 2^(1-15) = d * 2^-14!
      General formula:
        t0 = 19 - 2*m   (m=7 -> 5, m=8 -> 3, m=9 -> 1)
        rows = 24 - m   (m=7 -> 17, m=8 -> 16, m=9 -> 15)
        D_bits = 25 - m (m=7 -> 18, m=8 -> 17, m=9 -> 16)
      Check P = (D / d) * 2^(m+2) (from EXACT SAME div2_fast!):
        P ~ -(delta / d^2) * 2^(5+m) * 2^(m+2) = -(delta / d^2) * 2^(2m+7)
        Since c0^2 = 2^(20-2m) * d^2, epsilon = delta / c0^2 = delta / (2^(20-2m) * d^2):
        -(1/2)*epsilon * 2^26 = -(delta / d^2) * 2^(2m + 5) ... WAIT!
        Check factor of 4!!
        m=7: c0 = 4*d -> 2*c0 = 8*d -> delta/(2*c0) = delta/(8*d).
             -(delta/(8*d)) * 2^15 = -(delta/d) * 2^12!!
             Then DIV2 computes (D/d) * 2^9 = -(delta/d^2) * 2^21.
             And -(1/2)*epsilon * 2^26 = -(delta / (32*d^2)) * 2^26 = -(delta/d^2) * 2^21!! EXACT MATCH!!
        m=8: c0 = 2*d -> 2*c0 = 4*d -> delta/(2*c0) = delta/(4*d).
             -(delta/(4*d)) * 2^15 = -(delta/d) * 2^13!!
             Then DIV2 computes (D/d) * 2^10 = -(delta/d^2) * 2^23.
             And -(1/2)*epsilon * 2^26 = -(delta / (8*d^2)) * 2^26 = -(delta/d^2) * 2^23!! EXACT MATCH!!
        m=9: c0 = d -> 2*c0 = 2*d -> delta/(2*c0) = delta/(2*d).
             -(delta/(2*d)) * 2^15 = -(delta/d) * 2^14!!
             Then DIV2 computes (D/d) * 2^11 = -(delta/d^2) * 2^25.
             And -(1/2)*epsilon * 2^26 = -(delta / (2*d^2)) * 2^26 = -(delta/d^2) * 2^25!! EXACT MATCH!!
    """
    if rows is None:
        rows = 24 - m
    d_bits = 22 - m
    t0 = 19 - 2 * m
    d = 2 * Q + 1
    if mux_upto is None:
        mux_upto = rows

    # V holds remainder in units of 2^(-F1), initially delta << F1
    V = _wrap(delta.astype(np.int64) << F1, d_bits + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0

    for j in range(1, rows + 1):
        t = t0 - j  # shift of d at row j
        # Exact rows while t >= -F1!
        # Wait: when t == -F1 - 1, p = -F1, cin = s[j] (like DIV2 t=-1)!
        # When t == -F1 - 2, p = -F1, cin = d[0]? No, d[1] = Q[0]!
        # Wait: if we allocate the LAST fractional wire at -F1 ONLY when t == -F1 - 3 (like DIV2 F2=1)?
        # Even simpler: keep exact wires 0 down to -(F1 - 1) when t >= -(F1-1), then at t = -F1 use p=-(F1-1) cin=s[j],
        # at t = -F1-1 use p=-(F1-1) cin=v[0], and at t <= -F1-2 allocate r[-F1] with ext = s[prev]^v[0] and mux!
        # Let's model BOTH:
        #   - "clean": allocate r[-1..-F1] as zeros as t drops through -1..-F1 (EXACT until t = -F1!),
        #     then at t = -F1-1: cin = s[j]; at t = -F1-2: cin = dig(-F1-1); at t <= -F1-3: mux(dig(-F1-1), dig(-F1-2))!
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
            elif t == -F1 - 2 or j > mux_upto:
                cin = dig_d(-F1 - 1)
            else:
                cin = np.where(s[j] == 1, dig_d(-F1 - 1), dig_d(-F1 - 2))

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = d_bits - j + F1
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((V_next < -lim) | (V_next >= lim)))
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return s, D, wraps


def price_div1_lin(m, F1, Q=36):
    """Exact Tape(Q) gate count of linear DIV1_lin (delta / d) for m in {7, 8, 9}."""
    d_bits = 22 - m
    d_w = m + 2
    t0 = 19 - 2 * m
    rows = 24 - m
    # Live before DIV1: delta (22-m) + v (m) + F (4) + rare (1) = 27 -> 9 free fwd, 10 free rev (incl. rare!)
    C_base_fwd = Q - 27
    C_base_rev = Q - 26  # c.rare is free in DIV1 reverse!
    alloc_frac = 0
    tot_f = tot_r = 0.0
    row_details = []
    for j in range(1, rows + 1):
        t = t0 - j
        if t < 0 and -t > alloc_frac and alloc_frac < F1:
            alloc_frac = -t
        C_fwd = C_base_fwd - alloc_frac
        C_rev = C_base_rev - alloc_frac
        p = max(t, -F1)
        # Window is [p .. d_bits - j] -> length = (d_bits - j) - p + 1?
        # Check! Before row j, V has bits [-(alloc_frac) .. d_bits - j], and sign s_j is bit (d_bits - j)!
        # So target window BELOW sign s_j is [p .. d_bits - j - 1], length = (d_bits - j) - p!
        # Check m=8, d_bits=14, j=1, t=2: target is delta[2..12] (len 11!), sign is delta[13]!
        # Wait: d*2^2 has bits 2..11 (10 bits) + 1 sign bit at 12? Let's verify:
        #   before j=1, |delta| <= 8*d <= 8184 < 2^13 -> delta[13] IS the sign bit!
        #   Adding/sub d*2^2 into delta[2..12] (11 bits) leaves new sign at delta[12]!
        w_win = (d_bits - j) - p
        # Note: if t >= -F1 (exact row): src is d (d_w bits, src0=ONE, cin=None), target len = w_win (== d_w + 1!)
        # If t == -F1 - 1: cin = s_j (wire), src0 = v[0], target len = w_win
        # If t == -F1 - 2: cin = v[0] (wire), target len = w_win
        # If t <= -F1 - 3: mux -> +1 virtual bit (target len = w_win + 1), cin = s_j (wire)
        if t >= -F1:
            # First exact row where new zero wire r[t] enters: r[t] is 0, adding ONE flips r[t] to 1 and c1 = 0!
            # Wait: let's be conservative and price standard row(w_win, src0=ONE, cin=None)
            # (actually when r[t]==0 initially, bit 0 is constant 0 -> EVEN CHEAPER by -1 T!)
            f, r = price_row(w_win, C_rev, cin_is_wire=False, src0_one=True, C_fwd=C_fwd, tag="DIV1")
        elif t in (-F1 - 1, -F1 - 2):
            f, r = price_row(w_win, C_rev, cin_is_wire=True, src0_one=False, C_fwd=C_fwd, tag="DIV1")
        else:
            if w_win >= 2:
                f, r = price_row(w_win + 1, C_rev, cin_is_wire=True, src0_one=False, C_fwd=C_fwd, tag="DIV1")
            elif w_win == 1:
                f, r = 2.0, 2.0  # sign-only mux
            else:
                f, r = 0.0, 0.0
        tot_f += f; tot_r += r
        row_details.append((j, t, p, w_win, C_rev, f, r))
    # Plus erasing the F1 fractional wires at the end of DIV1 (like DIV1_LOW / DIV2_LOW)!
    # Wait: if F1=4, how many fractional wires must be restored/erased at DIV1_LOW?
    # At the end of row `rows` (j=16 for m=8): s[17] is bit (14-16) = -2!
    # Wait: bits -2, -1, 0..13 are ALREADY the 17 bits of D (`s[1]..s[17]` = delta[13..0], r[-1], r[-2])!!
    # So ONLY r[-3] and r[-4] (ONLY TWO wires if F1=4, ONLY ONE wire if F1=3!!) need to be erased in DIV1_LOW!!
    n_erase = max(0, F1 - 2)
    return tot_f, tot_r, n_erase, row_details


def h_taylor_exact(m, L, parity_force=True):
    """Exact midpoint Taylor f(P) = (3/2) P^2/2^25 + (5/2) P^3/2^51 + (35/8) P^4/2^77."""
    P_bits = 26 - m
    B = P_bits - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    # 1/sqrt(1 - 2*pf) - 1 - pf = (3/2)pf^2 + (5/2)pf^3 + (35/8)pf^4 + ...
    val = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**27)
    h = np.rint(val).astype(np.int64)
    h = np.clip(h, 0, (1 << P_bits) - 2)
    if parity_force:
        h ^= (h ^ t) & 1
    return h


def main():
    t0 = time.time()
    print("=== PART 1: EXACT TAPE(36) GATE COST OF LINEAR DIV1_lin (delta / d) ===")
    for m in (7, 8, 9):
        for F1 in (3, 4, 5):
            f, r, ne, det = price_div1_lin(m, F1, Q=36)
            print(f"  m={m} F1_lin={F1}: fwd={f:6.2f} rev={r:6.2f} TOT={f+r:6.2f} T (erase {ne} frac wires; last row w={det[-1][3]})")
            if m == 8 and F1 == 4:
                for row_d in det:
                    print(f"      j={row_d[0]:2d} t={row_d[1]:+3d} p={row_d[2]:+2d} win={row_d[3]:2d} C_rev={row_d[4]} -> {row_d[5]:.2f} + {row_d[6]:.2f}")

    print("\n=== PART 2: EXACT 3,133,452-INPUT ACCURACY OF DIV1_lin + DIV2 + TAYLOR f(p) ===", flush=True)
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    for m in (8, 7, 9):
        k, n, q, dl = norm_root_m(x, m)
        d = 2 * q + 1
        print(f"\n--- m={m}: max |delta/d| = {np.max(np.abs(dl) / d):.6f} ---", flush=True)
        for F1 in (3, 4, 5):
            _, D, w1 = div1_lin(q, dl, m, F1=F1)
            if w1 > 0:
                print(f"  m={m} F1_lin={F1}: w1={w1} WRAPS! skipping.", flush=True)
                continue
            for F2, mu in [(1, 25 - m), (1, 0)]:
                _, P, w2 = div2_fast(q, D, m, F2=F2, mux_upto=mu)
                if w2 > 0:
                    print(f"  m={m} F1_lin={F1} F2={F2} mu={mu}: w2={w2} WRAPS!", flush=True)
                    continue
                for L in (7, 8, 9):
                    if m == 7 and L == 9:
                        continue
                    if m == 9 and L == 9:
                        continue
                    P_bits = 26 - m
                    B = P_bits - L
                    h = h_taylor_exact(m, L)
                    T = P >> L
                    hv = h[T + (1 << (B - 1))]
                    u = 2 * P + hv
                    # Clamp/check u overflow at x=4.. (n=2^20)
                    u_lim = 1 << P_bits
                    u_over = int(np.sum((u[3:] < -u_lim) | (u[3:] >= u_lim)))
                    if u_over > 0:
                        # Clamp u by -2 at top bin to test bulk margin
                        hv = np.where(u >= u_lim, hv - 2, hv)
                        u = 2 * P + hv
                    hP = hv >> 1
                    C_val = ((P & ((1 << L) - 1)) + hP) >> L
                    y0, _, w_bm = main_m(q, u, m, mux_stop=3)
                    y_bad = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
                    if w_bm or y_bad:
                        print(f"  SKIP m={m} F1={F1} F2={F2} mu={mu:2d} L={L} w_bm={w_bm} y_bad={y_bad} u_over={u_over}", flush=True)
                        continue
                    w0 = observable_std(y0, k)
                    m33, ch33, _, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=4)
                    y1, _, _ = main_m(q, u ^ 1, m, mux_stop=3)
                    wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
                    m33r, ch33r, _, _ = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=4)
                    m32r, ch32r, _, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=4) if m33r > 0 else (-1, 999.0, -1, None)
                    tag = "WIN!" if m33r > 0 else "FAIL"
                    print(
                        f"  {tag} m={m} F1={F1} F2={F2} mu={mu:2d} L={L} uo={u_over} hP=[{int(hP[3:].min()):3d},{int(hP[3:].max()):3d}] C=[{int(C_val[3:].min())},{int(C_val[3:].max())}] | "
                        f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) | REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
                        flush=True,
                    )

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
