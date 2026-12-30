# SPDX-License-Identifier: Apache-2.0
"""Decisive 3,133,452-input truth check on U19_B (18->19) across:
  1. D17 (16-row DIV1, F1=5) + EXACT infinite-precision DIV2 -> P18 (can D17 EVER pass 3.13M?)
  2. D18 (17-row DIV1 a=15, 16, 17) + DIV2(18) -> P18 = P19 >> 1 (raw AND relaxed U[0] AND mux_stop=4)
  3. DIV1_hyb(K=3,4,5,6, F1=5, 1ms) -> D17 & D18 -> P18 (raw AND relaxed U[0])
  4. D18 (exact sqrt rounded to 18 bits) + DIV2_17 -> check exact error budget!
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

import imodel as M
from numeric import main as skip_main
from router_opt import observable_lin
from phase1_u19_screen import phase_charge
from check_u19_3m_ceilings import solve_lp_3m_fast
from fast_models import load_or_build_cache, div2_18_fast, div2_17_fast
from screen_real_frontends_3m import make_h19
import screen_phase1_3m as hyb


def eval_both(label, U19, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=3):
    """Evaluate c0=0, c0=1, AND relaxed U[0] (fast_lp_relaxed) on ALL 3,133,449 inputs (x >= 4)."""
    U0 = np.minimum(2 * U19, 524286)
    U1 = np.minimum(2 * U19 + 1, 524286)
    eU0 = 2 * U19 - U_ideal4
    y0, _ = skip_main(q4, U0, mux_stop=mux_stop)
    w0 = observable_lin(y0, k4)
    m0, wx0, _ = solve_lp_3m_fast(w0, k4, t4, tol4)
    y1, _ = skip_main(q4, U1, mux_stop=mux_stop)
    w1 = observable_lin(y1, k4)
    m1, wx1, _ = solve_lp_3m_fast(w1, k4, t4, tol4)
    # Relaxed best-of-(c0=0, c0=1) using hyb.fast_lp_relaxed!
    off0 = np.zeros(len(q4), dtype=np.uint64)
    m_rel, wx_rel = hyb.fast_lp_relaxed(q4, U0, k4, t4, tol4, off0, use_clean_router=True, fmask=3, drop_bit0=False, start_ix=0)
    print(
        f"  {label:40s} | eU0=[{eU0.min():+6.2f},{eU0.max():+6.2f}] sp={eU0.max()-eU0.min():5.2f} | "
        f"c0=0:{m0:+12,d} | c0=1:{m1:+12,d} | relU0:{m_rel:+12,d} ({phase_charge(m_rel,33):6.2f}T)",
        flush=True,
    )
    return m0, m1, m_rel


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
    D17_a15 = D18_a15 >> 1
    D17_a16 = D18_a16 >> 1

    h6 = make_h19(6, shift=0, kind="exact", parity=False)
    h7 = make_h19(7, shift=0, kind="exact", parity=False)

    print("=== 1. CAN 17-bit D17 (16-row DIV1) PASS 3.13M EVEN WITH INFINITE-PRECISION DIV2?! ===", flush=True)
    for lbl, D17 in [("D17(F5,a15)", D17_a15), ("D17(F5,a16)", D17_a16)]:
        P18_ex = np.rint(D17.astype(np.float64) * 256.0 / d4).astype(np.int64)
        eP = P18_ex - P18_true4
        sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
        U19 = 2 * P18_ex + h6[(P18_ex >> 6) + 2048] + sh
        eval_both(f"{lbl}+EXACT_DIV2 L6 sh={sh:+d}", U19, q4, k4, x4, t4, tol4, U_ideal4)
        # Also with hardware DIV2_17 (mux, s)
        _, P18_hw = div2_17_fast(q4, D17, j9_mode="s", mode="mux")
        eP2 = P18_hw - P18_true4
        sh2 = int(round(-float(np.mean(4.0 * eP2)) / 2.0))
        U19_hw = 2 * P18_hw + h6[(P18_hw >> 6) + 2048] + sh2
        eval_both(f"{lbl}+D2_17(mux,s) L6 sh={sh2:+d}", U19_hw, q4, k4, x4, t4, tol4, U_ideal4)

    print("\n=== 2. 18-bit D18 (skip DIV1 a=15,16) + DIV2(18) -> P18=P19>>1 (raw, relU0, ms=4) ===", flush=True)
    for lbl, D18 in [("D18(a15)", D18_a15), ("D18(a16)", D18_a16)]:
        for j10 in ("s", "1ms"):
            _, P19 = div2_18_fast(q4, D18, j10_mode=j10, mode="mux")
            P18 = P19 >> 1
            eP = P18 - P18_true4
            sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
            for dsh in (-1, 0):
                U19 = 2 * P18 + h6[(P18 >> 6) + 2048] + (sh + dsh)
                eval_both(f"{lbl}+D2({j10})>>1 L6 sh={sh+dsh:+d}", U19, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=3)
            if lbl == "D18(a15)" and j10 == "s":
                U19 = 2 * P18 + h6[(P18 >> 6) + 2048] + 0
                eval_both(f"{lbl}+D2(s)>>1 L6 sh=+0 (ms=4)", U19, q4, k4, x4, t4, tol4, U_ideal4, mux_stop=4)

    print("\n=== 3. DIV1_hyb(K=4,5,6, F1=5, 1ms) -> D18 & D17 -> P18 ===", flush=True)
    for K in (4, 5, 6):
        _, D18_h, ovf = hyb.div1_hyb_exact_hw(q4, dr4, K=K, F1=5, cut_mode="1ms")
        # Check D18_h + DIV2(18, s) -> P19 >> 1
        _, P19_h = div2_18_fast(q4, D18_h, j10_mode="s", mode="mux")
        P18_h = P19_h >> 1
        eP = P18_h - P18_true4
        sh = int(round(-float(np.mean(4.0 * eP)) / 2.0))
        print(f"  [HYB K={K} F5 1ms] ovf={ovf} | eP18=[{eP.min():+.3f},{eP.max():+.3f}] sp={eP.max()-eP.min():.3f}", flush=True)
        for dsh in (-1, 0):
            U19 = 2 * P18_h + h6[(P18_h >> 6) + 2048] + (sh + dsh)
            eval_both(f"HYB(K={K})+D2_18(s)>>1 L6 sh={sh+dsh:+d}", U19, q4, k4, x4, t4, tol4, U_ideal4)
        # Also check D17_h = D18_h >> 1 + EXACT_DIV2!
        D17_h = D18_h >> 1
        P18_h17 = np.rint(D17_h.astype(np.float64) * 256.0 / d4).astype(np.int64)
        sh17 = int(round(-float(np.mean(4.0 * (P18_h17 - P18_true4))) / 2.0))
        U19_17 = 2 * P18_h17 + h6[(P18_h17 >> 6) + 2048] + sh17
        eval_both(f"HYB(K={K})_D17+EXACT_D2 L6 sh={sh17:+d}", U19_17, q4, k4, x4, t4, tol4, U_ideal4)


if __name__ == "__main__":
    main()
