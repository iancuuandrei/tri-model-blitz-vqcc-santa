# SPDX-License-Identifier: Apache-2.0
"""Exact 3,133,452-input LP margin ceiling test for ALL U19_B (18->19) and U19_P19 (19->19) architectures."""
from __future__ import annotations

import os, sys, time, math
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
ROUTER_OPT = ARCH / "router_opt"
for _p in (HERE, SKIP, SKIP / "vendor", ROUTER_OPT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import imodel as M
from numeric import main as skip_main, reference
from folded import correction
from router_opt import observable_lin
from phase1_u19_screen import load_domain, phase_charge, div1_model, div2_17_model


def solve_lp_3m_fast(w, k_route, target, tol, drop_bit0=False):
    """Fast exact cutting-plane 3,133,452-input minimax LP (uses 3x11-bit L1 LUT -> ~1.2s per config!)."""
    n_rot = 32 if drop_bit0 else 33
    w_eff = (w & ~np.int64(1)) if drop_bit0 else w
    err0 = ((w_eff.astype(np.uint64) << 28) - target).view(np.int64)
    n = len(w)

    # Pre-slice 3 x 11-bit chunks for ultra-fast LUT evaluation over 3.13M rows!
    c0_idx = (w_eff & 0x7FF).astype(np.int32)
    c1_idx = ((w_eff >> 11) & 0x7FF).astype(np.int32)
    c2_idx = ((w_eff >> 22) & 0x7FF).astype(np.int32)
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)

    # Seed active set
    idx_set = set(range(0, 64))
    for arr in (err0 - tol, -err0 - tol):
        top = np.argpartition(arr, -256)[-256:]
        idx_set.update(int(i) for i in top)
    for kk in range(10):
        m = np.flatnonzero(k_route == kk)
        if len(m):
            sub_r = err0[m]
            idx_set.add(int(m[np.argmax(sub_r)]))
            idx_set.add(int(m[np.argmin(sub_r)]))
            if len(m) > 30:
                rng = np.random.default_rng(100 + kk)
                idx_set.update(int(i) for i in rng.choice(m, 30, replace=False))

    bits_range = np.arange(1 if drop_bit0 else 0, 33, dtype=np.int64)
    c_obj = np.zeros(n_rot + 2, dtype=np.float64)
    c_obj[-1] = -1.0
    bounds = [(None, None)] * (n_rot + 2)

    for it in range(25):
        idx = np.array(sorted(idx_set), dtype=np.int64)
        A_bits = ((w_eff[idx, None] >> bits_range[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(idx), 1), dtype=np.float64)
        A_ub = np.vstack([
            np.hstack([A_bits, ones, ones]),
            np.hstack([-A_bits, -ones, ones]),
        ])
        b_ub = np.concatenate([
            (tol[idx] - err0[idx]).astype(np.float64),
            (tol[idx] + err0[idx]).astype(np.float64),
        ])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return -10**18, -1, it
        sol = res.x
        d_full = np.zeros(33, dtype=np.int64)
        d_full[1 if drop_bit0 else 0 :] = np.rint(sol[:n_rot]).astype(np.int64)
        bias_int = int(round(sol[n_rot]))
        t_est = sol[-1]

        # Build 3 LUTs of size 2048 -> O(n) single-pass lookup!
        L0 = lut_bits @ d_full[0:11]
        L1 = lut_bits @ d_full[11:22]
        L2 = lut_bits @ d_full[22:33]
        acc = err0 + bias_int + L0[c0_idx] + L1[c1_idx] + L2[c2_idx]
        sl = tol - np.abs(acc)
        worst_i = int(np.argmin(sl))
        worst_slack = int(sl[worst_i])
        bad = np.flatnonzero(sl < t_est - 2.0)
        if len(bad) == 0:
            return worst_slack, worst_i, it + 1
        if len(bad) > 128:
            bad = bad[np.argpartition(sl[bad], 128)[:128]]
        prev_len = len(idx_set)
        idx_set.update(int(b) for b in bad)
        if len(idx_set) == prev_len:
            return worst_slack, worst_i, it + 1
    return worst_slack, worst_i, 25


def eval_U(label, U, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=3):
    t0 = time.time()
    eU = U - U_ideal4
    Uc = np.minimum(U, 524286)
    ovf = int(np.count_nonzero(U > 524286))
    y, _ = skip_main(q4, Uc, mux_stop=mux_stop)
    ovf_y = int(np.count_nonzero(y >= (1 << 26)))
    w = observable_lin(y, k4)
    m33, wx, its = solve_lp_3m_fast(w, k4, t4, tol4, drop_bit0=False)
    m32 = -10**18
    if m33 > 100_000_000:
        m32, _, _ = solve_lp_3m_fast(w, k4, t4, tol4, drop_bit0=True)
    dt = time.time() - t0
    p33 = phase_charge(m33, 33)
    p32 = phase_charge(m32, 32)
    extra32 = f" | M32={m32:+12,d} ({p32:.2f}T)" if m32 > -10**17 else ""
    print(
        f"  {label:42s} | eU=[{eU.min():+6.2f},{eU.max():+6.2f}] sp={eU.max()-eU.min():5.2f} ovf={ovf:2d}/{ovf_y} | "
        f"M33={m33:+13,d} ({p33:6.2f}T, wx={int(x4[wx])}, it={its:2d}, {dt:.1f}s){extra32}",
        flush=True,
    )
    return m33


def main():
    x, k_route, q_in, dr_in, target, tol = load_domain()
    m4 = x >= 4
    x4, k4, q4, dr4, t4, tol4 = x[m4], k_route[m4], q_in[m4], dr_in[m4], target[m4], tol[m4]
    d4 = 2 * q4 + 1
    n4 = x4 << (2 * k4)
    y_ideal4 = t4.astype(np.float64) / (2.0 ** (28 + k4))
    U_ideal4 = y_ideal4 * d4.astype(np.float64) / 128.0 - (1 << 27)
    p_true4 = 1.0 - np.sqrt(n4.astype(np.float64)) / (4.0 * d4.astype(np.float64))
    P18_true4 = p_true4 * (2**25)
    P19_true4 = p_true4 * (2**26)

    print("\n=== A. INFORMATION-THEORETIC 3.13M CEILINGS (ZERO DIV1/DIV2 ERROR, ZERO TAPS) ===", flush=True)
    eval_U("A1: U_perf (exact 20b U)", np.rint(U_ideal4).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4)
    eval_U("A2: 2*round(U_ideal/2) (ideal 19b U19 c0)", 2 * np.rint(U_ideal4 / 2.0).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4)
    eval_U("A3: 2*floor(U_ideal/2)+1 (ideal 19b c1)", 2 * np.floor(U_ideal4 / 2.0).astype(np.int64) + 1, q4, k4, x4, t4, tol4, U_ideal4)
    eval_U("A4: 4*round(U_ideal/4) (step-4 U19)", 4 * np.rint(U_ideal4 / 4.0).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4)

    for nm, P18x in [("P18_round", np.rint(P18_true4).astype(np.int64)), ("P18_floor", np.floor(P18_true4).astype(np.int64))]:
        px = P18x * (2.0 ** -25)
        U19_ex = 2 * P18x + np.rint((2**26) * (px**2 + px**3)).astype(np.int64)
        eval_U(f"A5: {nm} + exactH c0=0", 2 * U19_ex + 0, q4, k4, x4, t4, tol4, U_ideal4)
        eval_U(f"A5: {nm} + exactH c0=1", 2 * U19_ex + 1, q4, k4, x4, t4, tol4, U_ideal4)
        for L in (5, 6, 7):
            half = 1 << (17 - L)
            tt = np.arange(-half, half, dtype=np.int64)
            pp = (tt + 0.5) * (2.0 ** (L - 25))
            hh = np.rint((2**26) * (pp**2 + pp**3)).astype(np.int64)
            U19_no = 2 * P18x + hh[(P18x >> L) + half]
            hh_p = hh ^ ((hh ^ tt) & 1)
            U19_pa = 2 * P18x + hh_p[(P18x >> L) + half]
            eval_U(f"A6: {nm} L={L} noPar c0=0", 2 * U19_no, q4, k4, x4, t4, tol4, U_ideal4)
            eval_U(f"A6: {nm} L={L} Par   c0=0", 2 * U19_pa, q4, k4, x4, t4, tol4, U_ideal4)

    print("\n=== B. ACTUAL SKIP DIV1(F5, a=15/16/17) + DIV2(18) -> P19 -> U19_P19 (19b->19b) vs U19_B (18b->19b) ===", flush=True)
    h_skip = correction()
    for adapt in (15, 16):
        _, D18, _ = div1_model(q4, dr4, rows=17, F1=5, adapt_upto=adapt)
        z18, _ = M.div2(q4, D18, rows=18)
        _, P19 = M.quotient(z18)
        U_sk = 2 * P19 + h_skip[(P19 >> 7) + 2048]
        eval_U(f"B0: a={adapt} U_skip (20b, no taps)", U_sk, q4, k4, x4, t4, tol4, U_ideal4)
        eval_U(f"B1: a={adapt} 2*(U_skip>>1)+0 (19b U)", 2 * (U_sk >> 1), q4, k4, x4, t4, tol4, U_ideal4)
        eval_U(f"B1: a={adapt} 2*(U_skip>>1)+1 (19b U)", 2 * (U_sk >> 1) + 1, q4, k4, x4, t4, tol4, U_ideal4)
        # 19b P19 -> 19b U19 = P19 + H19(P19 >> L)!
        for L in (7, 8):
            half = 1 << (18 - L)
            tt = np.arange(-half, half, dtype=np.int64)
            pp = (tt + 0.5) * (2.0 ** (L - 26))
            hh = np.rint((2**26) * (pp**2 + pp**3)).astype(np.int64)
            for sh in (-2, -1, 0):
                U19_p = P19 + (hh[(P19 >> L) + half] + sh)
                eval_U(f"B2: a={adapt} P19->U19 L={L} sh={sh:+d} c0=0", 2 * U19_p, q4, k4, x4, t4, tol4, U_ideal4)
                eval_U(f"B2: a={adapt} P19->U19 L={L} sh={sh:+d} c0=1", 2 * U19_p + 1, q4, k4, x4, t4, tol4, U_ideal4)
        # 18b P18 = P19 >> 1 -> 19b U19 = 2*P18 + H19(P18 >> L)
        P18 = P19 >> 1
        for L in (6, 7):
            half = 1 << (17 - L)
            tt = np.arange(-half, half, dtype=np.int64)
            pp = (tt + 0.5) * (2.0 ** (L - 25))
            hh = np.rint((2**26) * (pp**2 + pp**3)).astype(np.int64)
            for sh in (-1, 0, 1):
                U19_b = 2 * P18 + hh[(P18 >> L) + half] + sh
                eval_U(f"B3: a={adapt} P19>>1 L={L} noPar sh={sh:+d} c0=1", 2 * U19_b + 1, q4, k4, x4, t4, tol4, U_ideal4)

    print("\n=== C. CHECK DIV1_lin / DIV1_hyb + DIV2 -> P19 -> U19_P19 AND P18 -> U19_B ===", flush=True)
    # Check DIV1_hyb (exact signature from screen_phase1_3m.py) and exact D18/D17 + D2_17!
    # Also check D18(a=15) with DIV2 j10=1ms!
    for j10_1ms in (False, True):
        # Quick custom DIV2 18-row with j10 = 1ms vs s
        _, D18, _ = div1_model(q4, dr4, rows=17, F1=5, adapt_upto=15)
        V = D18.astype(np.int64) << 1
        zz = {1: (V < 0).astype(np.int64)}
        def dig2(pos, j):
            i = pos - (9 - j)
            if i == 0 or i == 8: return 1
            if 1 <= i <= 7: return (q4 >> (i - 1)) & 1
            return 0
        for j in range(1, 19):
            p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
            T = np.zeros_like(V)
            for pos in range(p, 19):
                T = T + (dig2(pos, j) << (pos + 1))
            if j <= 9: cin = 0
            elif j == 10: cin = (1 - zz[j]) if j10_1ms else zz[j]
            elif j == 11: cin = dig2(-1, j)
            else: cin = np.where(zz[j] == 1, dig2(p - 1, j), dig2(p - 2, j))
            ext = (zz[11] ^ (q4 & 1)) if j == 12 else 0
            V = V + ext - (1 - 2 * zz[j]) * (T + (cin << (p + 1)))
            V = M._wrap(V, (18 if j == 1 else 19 - j) + 1)
            zz[j + 1] = (V < 0).astype(np.int64)
        _, P19_j10 = M.quotient(zz)
        eP = P19_j10 - P19_true4
        print(f"  DIV1(a=15)+DIV2(j10_1ms={j10_1ms}): eP19=[{eP.min():+.3f},{eP.max():+.3f}] span={eP.max()-eP.min():.3f}", flush=True)
        half = 1 << 11
        tt = np.arange(-half, half, dtype=np.int64)
        pp = (tt + 0.5) * (2.0 ** (7 - 26))
        hh = np.rint((2**26) * (pp**2 + pp**3)).astype(np.int64)
        for sh in (-1, 0, 1):
            U19_p = P19_j10 + hh[(P19_j10 >> 7) + half] + sh
            eval_U(f"C1: j10_1ms={int(j10_1ms)} P19->U19 L=7 sh={sh:+d} c0=0", 2 * U19_p, q4, k4, x4, t4, tol4, U_ideal4)
            eval_U(f"C1: j10_1ms={int(j10_1ms)} P19->U19 L=7 sh={sh:+d} c0=1", 2 * U19_p + 1, q4, k4, x4, t4, tol4, U_ideal4)
        # Also P18 = P19_j10 >> 1!
        P18_j = P19_j10 >> 1
        tt6 = np.arange(-2048, 2048, dtype=np.int64)
        pp6 = (tt6 + 0.5) * (2.0 ** (6 - 25))
        hh6 = np.rint((2**26) * (pp6**2 + pp6**3)).astype(np.int64)
        for sh in (0, 1):
            U19_b = 2 * P18_j + hh6[(P18_j >> 6) + 2048] + sh
            eval_U(f"C2: j10_1ms={int(j10_1ms)} P18->U19 L=6 sh={sh:+d} c0=1", 2 * U19_b + 1, q4, k4, x4, t4, tol4, U_ideal4)

    # Also test mux_stop=4 on A2, B1, C1!
    print("\n=== D. CHECK mux_stop=4 (BM_TAIL j=4 mux, +2 T) on best candidates ===", flush=True)
    _, D18, _ = div1_model(q4, dr4, rows=17, F1=5, adapt_upto=15)
    z18, _ = M.div2(q4, D18, rows=18)
    _, P19 = M.quotient(z18)
    U_sk = 2 * P19 + h_skip[(P19 >> 7) + 2048]
    eval_U("D1: U_skip (ms=4)", U_sk, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=4)
    eval_U("D2: 2*(U_skip>>1)+0 (ms=4)", 2 * (U_sk >> 1), q4, k4, x4, t4, tol4, U_ideal4, mux_stop=4)
    eval_U("D3: 2*(U_skip>>1)+1 (ms=4)", 2 * (U_sk >> 1) + 1, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=4)
    P18 = P19 >> 1
    tt6 = np.arange(-2048, 2048, dtype=np.int64)
    pp6 = (tt6 + 0.5) * (2.0 ** (6 - 25))
    hh6 = np.rint((2**26) * (pp6**2 + pp6**3)).astype(np.int64)
    eval_U("D4: P19>>1 L=6 noPar sh=0 c0=1 (ms=4)", 2 * (2 * P18 + hh6[(P18 >> 6) + 2048]) + 1, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=4)


if __name__ == "__main__":
    main()
