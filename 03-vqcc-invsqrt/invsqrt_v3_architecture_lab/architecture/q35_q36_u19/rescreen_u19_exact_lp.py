# SPDX-License-Identifier: Apache-2.0
"""Re-run exact 3,133,452-input U19_B screen using guaranteed-convergent scaled LP solver!"""
from __future__ import annotations

import os, sys, time, json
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
from fast_models import load_or_build_cache, div2_18_fast, div2_17_fast
from screen_real_frontends_3m import make_h19
from exact_lp_3m import solve_lp_3m_exact
import screen_phase1_3m as hyb


def run_test(label, P18, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h_tab, L, shifts, do_32=True):
    eP = P18 - P18_true4
    half = 1 << (17 - L)
    T = P18 >> L
    best = (-10**18, None)
    for sh in shifts:
        U19 = 2 * P18 + h_tab[T + half] + sh
        u_ovf = int(np.count_nonzero((U19 < -(1 << 18)) | (U19 >= (1 << 18))))
        C_car = (U19 >> (L + 1)) - T
        for c0 in (0, 1):
            U = 2 * U19 + c0
            eU = U - U_ideal4
            ovf_top = int(np.count_nonzero(U > 524286))
            Uc = np.minimum(U, 524286)
            y, _ = skip_main(q4, Uc, mux_stop=3)
            w = observable_lin(y, k4)
            ts = time.time()
            m33, wx, _, _, lp_m, its = solve_lp_3m_exact(w, k4, t4, tol4, drop_bit0=False)
            dt = time.time() - ts
            gap = lp_m - m33
            m32_s = ""
            m32 = -10**18
            if do_32 and m33 > 80_000_000:
                m32, _, _, _, _, _ = solve_lp_3m_exact(w, k4, t4, tol4, drop_bit0=True)
                m32_s = f" | M32={m32:+12,d} ({phase_charge(m32,32):6.2f}T)"
            print(
                f"  {label:32s} L={L} sh={sh:+d} c0={c0} | eU=[{eU.min():+5.2f},{eU.max():+5.2f}] sp={eU.max()-eU.min():5.2f} "
                f"uovf={u_ovf:2d} top={ovf_top:2d} C=[{C_car.min()},{C_car.max()}] | "
                f"M33={m33:+12,d} ({phase_charge(m33,33):6.2f}T, gap={gap:.0f}, it={its:2d}, wx={int(x4[wx])}, {dt:.1f}s){m32_s}",
                flush=True,
            )
            if m33 > best[0]:
                best = (m33, dict(label=label, L=L, sh=sh, c0=c0, m33=int(m33), m32=int(m32), u_ovf=u_ovf, ovf_top=ovf_top))
    return best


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

    D18_a15 = C["D18_a15"][m4]
    D18_a16 = C["D18_a16"][m4]
    h6 = make_h19(6, shift=0, kind="exact", parity=False)
    h7 = make_h19(7, shift=0, kind="exact", parity=False)
    h6_par = make_h19(6, shift=0, kind="exact", parity=True)

    print("=== 1. RE-CHECK D18(a15/a16) + DIV2(18) -> P19>>1 WITH SCALED EXACT LP ===", flush=True)
    _, P19_15s = div2_18_fast(q4, D18_a15, "s", "mux")
    run_test("D18(a15)+D2_18(mux,s)>>1 noPar", P19_15s >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [0, 1, 2])
    run_test("D18(a15)+D2_18(mux,s)>>1 PAR  ", P19_15s >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6_par, 6, [0, 1])
    run_test("D18(a15)+D2_18(mux,s)>>1 L7   ", P19_15s >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h7, 7, [0, 1])

    _, P19_15_1ms = div2_18_fast(q4, D18_a15, "1ms", "mux")
    run_test("D18(a15)+D2_18(mux,1ms)>>1    ", P19_15_1ms >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [1, 2, 3])

    _, P19_16s = div2_18_fast(q4, D18_a16, "s", "mux")
    run_test("D18(a16)+D2_18(mux,s)>>1 noPar", P19_16s >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [0, 1, 2])

    print("\n=== 2. RE-CHECK D17_round_true & D17(F5,a15/a16) WITH SCALED EXACT LP ===", flush=True)
    D17_rn = np.rint(D_true18 / 2.0).astype(np.int64)
    P18_17ex = np.rint(D17_rn * 512.0 / d4).astype(np.int64)
    run_test("D17_round_true + EXACT_D2     ", P18_17ex, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [-1, 0, 1])
    _, P19_17f2 = div2_18_fast(q4, D17_rn << 1, "s", "mux")
    run_test("D17_round_true + D2_17(F2=2)  ", P19_17f2 >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [-1, 0])

    P18_a15ex = np.rint((D18_a15 >> 1) * 512.0 / d4).astype(np.int64)
    run_test("D17(F5,a15) + EXACT_D2        ", P18_a15ex, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [1, 2])
    _, P18_a15_f1 = div2_17_fast(q4, D18_a15 >> 1, "s", "mux")
    run_test("D17(F5,a15) + D2_17(F2=1,mux) ", P18_a15_f1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [0, 1])

    print("\n=== 3. RE-CHECK D18_round_true + DIV2(18) & HYB(K=5,6) ===", flush=True)
    D18_rn = np.rint(D_true18).astype(np.int64)
    _, P19_rn = div2_18_fast(q4, D18_rn, "s", "mux")
    run_test("D18_round_true + D2_18(s)>>1  ", P19_rn >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [-1, 0, 1])
    for K in (5, 6):
        _, D18_h, ovf = hyb.div1_hyb_exact_hw(q4, dr4, K=K, F1=5, cut_mode="1ms")
        _, P19_h = div2_18_fast(q4, D18_h, "s", "mux")
        run_test(f"HYB(K={K},F5,1ms)_D18+D2_18>>1 ", P19_h >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, 6, [0, 1])


if __name__ == "__main__":
    main()
