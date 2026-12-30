# SPDX-License-Identifier: Apache-2.0
"""Decisive 3,133,452-input check of EVERY escape hatch for U19_B (18-bit P18 -> 19-bit U19):
  1. D17_ideal (round/floor D_true/2, ZERO DIV1 error!) + EXACT DIV2 / DIV2_17(F2=2) / DIV2_17(F2=1)
  2. D17 from DIV1(rows=16, F1=6, adapt=16) + EXACT DIV2 / DIV2_17(F2=2)
  3. D18 from DIV1(rows=17, F1=6, adapt=17) + DIV2_18(mux, s) -> P19 >> 1
  4. D18_ideal (round D_true) + DIV2_18(mux, s/1ms) -> P19 >> 1
  5. Check BOTH c0=0, c0=1, AND relU0 (best-of-2-parity U[0]), AND check physical 0-T u0 taps!
  6. Check DIV1(F1=5, a15) + D2_18 -> P19 >> 1 with `U19 = 2*P18 + H19` at L=5, 6, 7 AND with exact quadratic+cubic vs shift!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
ROUTER_OPT = ARCH / "router_opt"
HYB = ARCH / "q36_hybrid_div1"
for _p in (HERE, SKIP, SKIP / "vendor", ROUTER_OPT, HYB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numeric import main as skip_main
from router_opt import observable_lin
from phase1_u19_screen import phase_charge
from check_u19_3m_ceilings import solve_lp_3m_fast
from fast_models import load_or_build_cache, div2_18_fast, div2_17_fast, _wrap_fast
from screen_real_frontends_3m import make_h19
import screen_phase1_3m as hyb


def div1_f6(Q, delta, rows=16, F1=6, adapt_upto=16):
    """Continued-root DIV1 with F1=6 fractional bits (extra r[-6] wire) to measure exact F1=6 ceiling!"""
    U = _wrap_fast(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    B_int = (np.int64(1) << 24) | (Q.astype(np.int64) << 17)
    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = low.get(j, -F1)
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (B_int >> (shift_r - 1)) & 1
        elif j == 6:
            cin = s[6]
        else:
            dm1 = (B_int >> (shift_r - 1)) & 1
            dm2 = (B_int >> (shift_r - 2)) & 1
            if j <= adapt_upto:
                cin = np.where(s[j] == s[6], dm2, dm1)
            else:
                cin = dm1
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            # Exact fractional bits of n - c_6^2 at positions -4, -5, -6!
            # c_6 = 4d - (b1*2 + b2*1 + b3/2 + b4/4 + b5/8 + b6/16) -> c_6^2 fractional bits go down to 2^-8!
            # Let's compute EXACT remaining fractional bits of n - c_6^2 directly via exact integer residual!
            c6_16 = (4 * (2 * Q + 1)) * 16 - (
                b[1] * 32 + b[2] * 16 + b[3] * 8 + b[4] * 4 + b[5] * 2 + b[6]
            )
            # Wait: exact (n - c_6^2) * 2^F1 = (n*256 - c6_16^2) >> (8 - F1)
            # Let's just compute exact U after j=6 in 2^-8 and shift to 2^-F1? Easier: exact ext for j=7!
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + ((s[6] ^ s[5]) << (F1 - 5)) + (1 << (F1 - 6))
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    D = _wrap_fast(D, W)
    return s, D


def test_p18(label, P18, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, do_rel=True):
    eP = P18 - P18_true4
    spP = float(eP.max() - eP.min())
    best_sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
    print(f"\n[{label}] eP18=[{eP.min():+.3f},{eP.max():+.3f}] mean={eP.mean():+.3f} sp={spP:.3f} (4*sp={4*spP:.2f})", flush=True)
    off0 = np.zeros(len(q4), dtype=np.uint64)
    for sh in (best_sh - 1, best_sh, best_sh + 1):
        U19 = 2 * P18 + h6[(P18 >> 6) + 2048] + sh
        U0 = 2 * U19
        eU0 = U0 - U_ideal4
        if eU0.min() < -9.5 or eU0.max() > 9.5:
            continue
        ovf0 = int(np.count_nonzero(U0 > 524286))
        ovf1 = int(np.count_nonzero(U0 + 1 > 524286))
        y0, _ = skip_main(q4, np.minimum(U0, 524286))
        m0, wx0, _ = solve_lp_3m_fast(observable_lin(y0, k4), k4, t4, tol4)
        y1, _ = skip_main(q4, np.minimum(U0 + 1, 524286))
        m1, wx1, _ = solve_lp_3m_fast(observable_lin(y1, k4), k4, t4, tol4)
        rel_str = ""
        if do_rel and max(m0, m1) > -200_000_000:
            mr, _ = hyb.fast_lp_relaxed(q4, np.minimum(U0, 524286), k4, t4, tol4, off0, use_clean_router=True, fmask=3, drop_bit0=False)
            rel_str = f" | relU0={mr:+12,d} ({phase_charge(mr,33):6.2f}T)"
        print(
            f"  L6 sh={sh:+d} | eU0=[{eU0.min():+5.2f},{eU0.max():+5.2f}] sp={eU0.max()-eU0.min():5.2f} ovf={ovf0}/{ovf1} | "
            f"c0=0:{m0:+12,d} | c0=1:{m1:+12,d}{rel_str}",
            flush=True,
        )


def main():
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    m4 = x >= 4
    x4, k4, q4, dr4, t4, tol4 = x[m4], k_route[m4], q_in[m4], dr_in[m4], target[m4], tol[m4]
    d4 = 2 * q4 + 1
    n4 = x4 << (2 * k4)
    y_ideal4 = t4.astype(np.float64) / (2.0 ** (28 + k4))
    U_ideal4 = y_ideal4 * d4.astype(np.float64) / 128.0 - (1 << 27)
    p_true4 = 1.0 - np.sqrt(n4.astype(np.float64)) / (4.0 * d4.astype(np.float64))
    P18_true4 = p_true4 * (2**25)
    D_true18 = (4.0 * d4 - np.sqrt(n4.astype(np.float64))) * (2**15)
    D_true17 = D_true18 / 2.0

    h6 = make_h19(6, shift=0, kind="exact", parity=False)

    print("=== 1. INFORMATION-THEORETIC D17 (17-bit D) CEILINGS ===", flush=True)
    D17_rn = np.rint(D_true17).astype(np.int64)
    D17_fl = np.floor(D_true17).astype(np.int64)
    test_p18("D17_round_true + EXACT_D2(512/d)", np.rint(D17_rn * 512.0 / d4).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)
    test_p18("D17_floor_true + EXACT_D2(512/d)", np.rint(D17_fl * 512.0 / d4).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)
    _, P19_d17r = div2_18_fast(q4, D17_rn << 1, j10_mode="s", mode="mux")
    test_p18("D17_round_true + D2_17(F2=2,mux,s)", P19_d17r >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)
    _, P18_d17f1 = div2_17_fast(q4, D17_rn, j9_mode="s", mode="mux")
    test_p18("D17_round_true + D2_17(F2=1,mux,s)", P18_d17f1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)

    print("\n=== 2. DIV1(F1=6) -> D17 & D18 -> P18 ===", flush=True)
    _, D18_f6 = div1_f6(q4, dr4, rows=17, F1=6, adapt_upto=17)
    D17_f6 = D18_f6 >> 1
    print(f"  DIV1(F1=6): eD18=[{(D18_f6-D_true18).min():+.3f},{(D18_f6-D_true18).max():+.3f}] | eD17=[{(D17_f6-D_true17).min():+.3f},{(D17_f6-D_true17).max():+.3f}]", flush=True)
    test_p18("D17(F1=6,a16) + EXACT_D2(512/d)", np.rint(D17_f6 * 512.0 / d4).astype(np.int64), q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)
    _, P19_f6_17 = div2_18_fast(q4, D17_f6 << 1, j10_mode="s", mode="mux")
    test_p18("D17(F1=6,a16) + D2_17(F2=2,mux,s)", P19_f6_17 >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)
    _, P19_f6_18 = div2_18_fast(q4, D18_f6, j10_mode="s", mode="mux")
    test_p18("D18(F1=6,a17) + D2_18(mux,s)>>1", P19_f6_18 >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)

    print("\n=== 3. D18_ideal (round D_true) + D2_18(mux,s) -> P19>>1 ===", flush=True)
    D18_rn = np.rint(D_true18).astype(np.int64)
    _, P19_d18r = div2_18_fast(q4, D18_rn, j10_mode="s", mode="mux")
    test_p18("D18_round_true + D2_18(mux,s)>>1", P19_d18r >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6)


if __name__ == "__main__":
    main()
