# SPDX-License-Identifier: Apache-2.0
"""Test 19-bit P19 -> 19-bit U19 = P19 + H19(P19 >> L) (U = 2*U19 + c0, ZERO U[0] wire!)
across ALL 3,133,452 inputs:
  1. Exact 3.13M LP margin (both with skip's pre-DIV2 FOLD_K + SMALL_N on x=1..3,133,452 AND no-fold on x>=4)
  2. Exact collision analysis of P19 -> U19 on ALL 3,133,452 legal inputs (with U19 alone AND with (U19, v)!)
  3. Exact relaxed U[0] AND physical 23-bit post1 u0 taps!
  4. Check Q=35 & Q=36 feasibility!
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
from folded import correction
from exception import offset
from router_opt import observable_lin
from router import observable as skip_obs
from phase1_u19_screen import phase_charge
from fast_models import load_or_build_cache, div2_18_fast
from exact_lp_3m import solve_lp_3m_exact
import screen_phase1_3m as hyb


def make_h19_from_p19(L=7, shift=0, half_skip=False):
    """H19(T) for T = P19 >> L (19-bit signed P19, T has 19-L bits).
    U19 = P19 + H19(T), U = 2*U19 + c0 approximates 2*P19 + 2^27*(p^2 + p^3).
    """
    if half_skip:
        assert L == 7
        return (correction() >> 1) + shift
    W_T = 19 - L
    half = 1 << (W_T - 1)
    t = np.arange(-half, half, dtype=np.int64)
    p = (t + 0.5) * (2.0 ** (L - 26))
    return np.rint((2**26) * (p * p + p * p * p)).astype(np.int64) + shift


def check_recover_collisions(P19, U19, q_in, L):
    """Check how many collisions occur when recovering C = (U19 >> L) - (P19 >> L) from:
      1) U19 alone (all 19 bits)
      2) (U19, q_in)
      3) (T_new = U19 >> L, L_new = U19 & (2^L - 1)) -> same as U19 alone
      4) (folded top bits of T_new, U19[L-1], U19[L-2], q_in)
    """
    T = P19 >> L
    T_new = U19 >> L
    C = T_new - T
    # 1. Collisions on U19 alone across all 3.13M legal inputs!
    # Map U19 + 2^18 -> bitmask of seen C values (shift C by +2)
    mask_u = np.zeros(1 << 20, dtype=np.uint32)
    c_off = (C - int(C.min())).astype(np.uint32)
    assert c_off.max() < 31
    u_idx = (U19 + (1 << 19)).astype(np.int64)
    np.bitwise_or.at(mask_u, u_idx, np.uint32(1) << c_off)
    col_u = int(np.count_nonzero(mask_u & (mask_u - 1)))

    # 2. Collisions on (U19, q_in) across all 3.13M legal inputs!
    keys_uq = (u_idx << 7) | (q_in - 128)
    # Sort by keys_uq and check if any adjacent equal key has different C
    order = np.argsort(keys_uq)
    ks = keys_uq[order]
    cs = C[order]
    same = ks[1:] == ks[:-1]
    col_uq = int(np.count_nonzero(same & (cs[1:] != cs[:-1])))

    # 3. Collisions on (folded_top_k_of_Tnew, L_new_top_b, q_in)?
    return dict(
        c_min=int(C.min()), c_max=int(C.max()),
        u19_min=int(U19.min()), u19_max=int(U19.max()),
        col_U19_alone=col_u,
        col_U19_with_q=col_uq,
    )


def main():
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    D18_raw = C["D18_a15"]
    # Also pre-DIV2 folded D18 (EXACT skip FOLD_K!)
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    D18_fold = D18_raw ^ code_xor

    _, P19_raw = div2_18_fast(q_in, D18_raw, "s", "mux")
    _, P19_fold = div2_18_fast(q_in, D18_fold, "s", "mux")
    _, P19_raw_1ms = div2_18_fast(q_in, D18_raw, "1ms", "mux")

    m4 = x >= 4
    d = 2 * q_in + 1
    y_ideal = target.astype(np.float64) / (2.0 ** (28 + k_route))
    U_ideal = y_ideal * d.astype(np.float64) / 128.0 - (1 << 27)

    print("=== 1. NO-FOLD (x >= 4): 19-bit P19 -> 19-bit U19 = P19 + H19(P19 >> L) ===", flush=True)
    for tag, P19, L, sh, half_sk in [
        ("P19(s) half_skip L=7 sh=0",   P19_raw, 7,  0, True),
        ("P19(s) half_skip L=7 sh=+1",  P19_raw, 7, +1, True),
        ("P19(s) exactH19  L=7 sh=-1",  P19_raw, 7, -1, False),
        ("P19(s) exactH19  L=7 sh=0",   P19_raw, 7,  0, False),
        ("P19(s) exactH19  L=8 sh=-1",  P19_raw, 8, -1, False),
        ("P19(s) exactH19  L=8 sh=0",   P19_raw, 8,  0, False),
        ("P19(1ms) exactH  L=7 sh=+1",  P19_raw_1ms, 7, +1, False),
    ]:
        h = make_h19_from_p19(L=L, shift=sh, half_skip=half_sk)
        half = 1 << (18 - L)
        U19 = P19 + h[(P19 >> L) + half]
        info = check_recover_collisions(P19[m4], U19[m4], q_in[m4], L)
        U0 = np.minimum(2 * U19[m4], 524286)
        U1 = np.minimum(2 * U19[m4] + 1, 524286)
        eU0 = 2 * U19[m4] - U_ideal[m4]
        y0, _ = skip_main(q_in[m4], U0)
        m0, wx0, _, _, _, _ = solve_lp_3m_exact(observable_lin(y0, k_route[m4]), k_route[m4], target[m4], tol[m4])
        y1, _ = skip_main(q_in[m4], U1)
        m1, wx1, _, _, _, _ = solve_lp_3m_exact(observable_lin(y1, k_route[m4]), k_route[m4], target[m4], tol[m4])
        mr, _ = hyb.fast_lp_relaxed(q_in[m4], U0, k_route[m4], target[m4], tol[m4], np.zeros(np.count_nonzero(m4), np.uint64), use_clean_router=True, fmask=3, drop_bit0=False)
        print(
            f"  {tag:28s} | C=[{info['c_min']},{info['c_max']}] U19max={info['u19_max']} colU={info['col_U19_alone']:3d} colUQ={info['col_U19_with_q']} | "
            f"eU0=[{eU0.min():+5.2f},{eU0.max():+5.2f}] | c0=0:{m0:+11,d} | c0=1:{m1:+11,d} | relU0:{mr:+11,d} ({phase_charge(mr,33):6.2f}T)",
            flush=True,
        )

    print("\n=== 2. FULL 3,133,452 (x=1..3,133,452, WITH skip pre-DIV2 FOLD_K + SMALL_N!) ===", flush=True)
    for tag, L, sh, half_sk, use_sk_obs in [
        ("FOLD half_skip L=7 sh=0 skObs",  7,  0, True,  True),
        ("FOLD half_skip L=7 sh=0 linObs", 7,  0, True,  False),
        ("FOLD exactH19  L=7 sh=-1 skObs", 7, -1, False, True),
        ("FOLD exactH19  L=7 sh=-1 linObs",7, -1, False, False),
        ("FOLD exactH19  L=7 sh=0 linObs", 7,  0, False, False),
        ("FOLD exactH19  L=8 sh=-1 linObs",8, -1, False, False),
    ]:
        h = make_h19_from_p19(L=L, shift=sh, half_skip=half_sk)
        half = 1 << (18 - L)
        U19 = P19_fold + h[(P19_fold >> L) + half]
        info = check_recover_collisions(P19_fold, U19, q_in, L)
        U0 = np.minimum(2 * U19, 524286)
        U1 = np.minimum(2 * U19 + 1, 524286)
        obs = skip_obs if use_sk_obs else observable_lin
        y0, _ = skip_main(q_in, U0)
        m0, wx0, _, _, _, _ = solve_lp_3m_exact(obs(y0, k_route), k_route, target, tol, off_units=off_u)
        y1, _ = skip_main(q_in, U1)
        m1, wx1, _, _, _, _ = solve_lp_3m_exact(obs(y1, k_route), k_route, target, tol, off_units=off_u)
        mr, _ = hyb.fast_lp_relaxed(q_in, U0, k_route, target, tol, off_u, use_clean_router=(not use_sk_obs), fmask=3, drop_bit0=False)
        print(
            f"  {tag:32s} | C=[{info['c_min']},{info['c_max']}] U19max={info['u19_max']} colU={info['col_U19_alone']:3d} colUQ={info['col_U19_with_q']} | "
            f"c0=0:{m0:+11,d} (wx={wx0+1}) | c0=1:{m1:+11,d} (wx={wx1+1}) | relU0:{mr:+11,d} ({phase_charge(mr,33):6.2f}T)",
            flush=True,
        )


if __name__ == "__main__":
    main()
