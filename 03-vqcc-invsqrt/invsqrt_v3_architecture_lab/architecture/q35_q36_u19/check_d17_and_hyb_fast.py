# SPDX-License-Identifier: Apache-2.0
"""Fast 25-second 3,133,452-input exact check of:
  1. D17 (16-row DIV1 F1=5 a=15,16,17) + EXACT DIV2 (-D17? No, +D17*512/d!) & DIV2_17(F2=2)
  2. D18 (17-row DIV1 F1=5 a=16,17, and F1=6!) + DIV2_18(s/1ms) -> P19 >> 1 -> U19_B
  3. DIV1_hyb(K=3,4,5,6, F1=5, 1ms/s) -> D17 & D18 -> P18 -> U19_B
  4. Physical 23-bit post1 u0 taps test if needed!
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
from fast_models import load_or_build_cache, div2_18_fast, div2_17_fast, div1_fast, _wrap_fast
from screen_real_frontends_3m import make_h19
import screen_phase1_3m as hyb


def div2_17_f2_2(Q, D17, j9_mode="s", mode="mux"):
    """Exact 17-row DIV2 on 17-bit D17 with F2=2 fractional bits (u[-1], u[-2]) -> same precision as D18+F2=1!"""
    # Scale V = D17 << 2 (units 2^-2, positions -2..16).
    # Wait: D17 = D18 >> 1, so D17 << 2 = (D18 & ~1) << 1!
    # Running exact div2_18 on (D17 << 1) for 17 rows is IDENTICAL to F2=2 on D17!
    _, P19 = div2_18_fast(Q, D17 << 1, j10_mode=j9_mode, mode=mode)
    return P19 >> 1


def quick_eval(label, P18, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7=None):
    eP = P18 - P18_true4
    spP = float(eP.max() - eP.min())
    best_sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
    print(f"\n[{label}] eP18=[{eP.min():+.3f},{eP.max():+.3f}] mean={eP.mean():+.3f} sp={spP:.3f} (4*sp={4*spP:.2f})", flush=True)
    if 4 * spP > 19.5:
        print("  -> SKIP LP (4*sp > 19.5, far above 16.0 ceiling)", flush=True)
        return
    best_m = -10**18
    for sh in (best_sh - 1, best_sh, best_sh + 1):
        U19 = 2 * P18 + h6[(P18 >> 6) + 2048] + sh
        u_ovf = int(np.count_nonzero((U19 < -(1 << 18)) | (U19 >= (1 << 18))))
        for c0 in (0, 1):
            U = 2 * U19 + c0
            eU = U - U_ideal4
            ovf_top = int(np.count_nonzero(U > 524286))
            if eU.min() < -9.5 or eU.max() > 9.5:
                continue
            Uc = np.minimum(U, 524286)
            y, _ = skip_main(q4, Uc, mux_stop=3)
            w = observable_lin(y, k4)
            m33, wx, its = solve_lp_3m_fast(w, k4, t4, tol4)
            best_m = max(best_m, m33)
            p33 = phase_charge(m33, 33)
            print(
                f"  L6 sh={sh:+d} c0={c0} | eU=[{eU.min():+5.2f},{eU.max():+5.2f}] sp={eU.max()-eU.min():5.2f} "
                f"uovf={u_ovf} top={ovf_top:2d} | M33={m33:+12,d} ({p33:6.2f}T, wx={int(x4[wx])})",
                flush=True,
            )
    if best_m > 0 and h7 is not None:
        U19 = 2 * P18 + h7[(P18 >> 7) + 1024] + best_sh
        for c0 in (0, 1):
            U = 2 * U19 + c0
            eU = U - U_ideal4
            Uc = np.minimum(U, 524286)
            y, _ = skip_main(q4, Uc, mux_stop=3)
            w = observable_lin(y, k4)
            m33, wx, _ = solve_lp_3m_fast(w, k4, t4, tol4)
            print(
                f"  L7 sh={best_sh:+d} c0={c0} | eU=[{eU.min():+5.2f},{eU.max():+5.2f}] sp={eU.max()-eU.min():5.2f} | "
                f"M33={m33:+12,d} ({phase_charge(m33,33):6.2f}T, wx={int(x4[wx])})",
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
    D18_a15 = C["D18_a15"][m4]
    D18_a16 = C["D18_a16"][m4]

    h6 = make_h19(6, shift=0, kind="exact", parity=False)
    h7 = make_h19(7, shift=0, kind="exact", parity=False)

    print("=== 1. D17 (16-row DIV1) with EXACT DIV2 (512/d) and F2=2 DIV2 ===", flush=True)
    for lbl, D17 in [("D17(F5,a15)", D18_a15 >> 1), ("D17(F5,a16)", D18_a16 >> 1)]:
        P18_ex = np.rint(D17.astype(np.float64) * 512.0 / d4).astype(np.int64)
        quick_eval(f"{lbl}+EXACT_D2(512/d)", P18_ex, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)
        P18_f22 = div2_17_f2_2(q4, D17, j9_mode="s", mode="mux")
        quick_eval(f"{lbl}+D2_17(F2=2,mux,s)", P18_f22, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)

    print("\n=== 2. D18(a16) + DIV2(18, s/1ms) -> P19 >> 1 ===", flush=True)
    for j10 in ("s", "1ms"):
        _, P19 = div2_18_fast(q4, D18_a16, j10_mode=j10, mode="mux")
        quick_eval(f"D18(a16)+D2_18(mux,{j10})>>1", P19 >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)

    print("\n=== 3. DIV1_hyb(K=3,4,5,6, F1=5, 1ms/s) -> D18 & D17 -> P18 ===", flush=True)
    for K in (3, 4, 5, 6):
        for cm in ("1ms", "s"):
            if K == 3 and cm == "s":
                continue
            _, D18_h, ovf = hyb.div1_hyb_exact_hw(q4, dr4, K=K, F1=5, cut_mode=cm)
            if ovf:
                print(f"  [HYB K={K} {cm}] OVF={ovf}", flush=True)
                continue
            _, P19_h = div2_18_fast(q4, D18_h, j10_mode="s", mode="mux")
            quick_eval(f"HYB(K={K},F5,{cm})_D18+D2_18(s)>>1", P19_h >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)
            # Also check D17_h = D18_h >> 1 with EXACT_D2 and F2=2!
            D17_h = D18_h >> 1
            P18_h17 = np.rint(D17_h.astype(np.float64) * 512.0 / d4).astype(np.int64)
            quick_eval(f"HYB(K={K},F5,{cm})_D17+EXACT_D2", P18_h17, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)
            P18_h17_hw = div2_17_f2_2(q4, D17_h, j9_mode="s", mode="mux")
            quick_eval(f"HYB(K={K},F5,{cm})_D17+D2_17(F2=2)", P18_h17_hw, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)
            if K == 5 and cm == "1ms":
                # Also check j10=1ms and dm1 on HYB(K=5)!
                _, P19_h1 = div2_18_fast(q4, D18_h, j10_mode="1ms", mode="mux")
                quick_eval(f"HYB(K=5,F5,1ms)_D18+D2_18(1ms)>>1", P19_h1 >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)
                _, P19_hd = div2_18_fast(q4, D18_h, j10_mode="1ms", mode="dm1")
                quick_eval(f"HYB(K=5,F5,1ms)_D18+D2_18(dm1,1ms)>>1", P19_hd >> 1, q4, k4, x4, t4, tol4, U_ideal4, P18_true4, h6, h7)


if __name__ == "__main__":
    main()
