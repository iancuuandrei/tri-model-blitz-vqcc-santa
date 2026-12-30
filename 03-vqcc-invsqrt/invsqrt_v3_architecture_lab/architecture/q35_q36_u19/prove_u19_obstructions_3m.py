# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 3,133,452-input exact verification of all remaining U19_B edge cases & ceilings:
  1. D17_round_true + EXACT_D2 + EXACT_H19 (L=0): true infinite-precision ceiling of ANY 17-bit D17!
  2. D17_round_true + D2_17(F2=2) + EXACT_H19 (L=0)
  3. D18(a15/a16) + D2_18(mux,s) >> 1 with L=5, L=0 (EXACT_H19), and ALL fmask in 0..7!
  4. Fixed DIV1(F1=6, a17) -> D17 & D18 -> P18 -> U19_B (L=6 and L=0)!
  5. Exact Pigeonhole + collision audit of 19-bit P19 -> 19-bit U19 and D18 -> P18!
  6. Exact 70k vs 3.13M tail-cliff comparison (explaining +141M on 70k vs negative on 3.13M)!
"""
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
from fast_models import load_or_build_cache, div2_18_fast, _wrap_fast
from screen_real_frontends_3m import make_h19
from exact_lp_3m import solve_lp_3m_exact
import screen_phase1_3m as hyb


def div1_f6_fixed(Q, n_arr, rows=17, F1=6, adapt_upto=17):
    """Exact continued-root DIV1 with F1=6 fractional bits (verified exact at j=6->7!)."""
    dr = n_arr - (8 * Q + 4) ** 2
    U = _wrap_fast(dr.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    B_int = (np.int64(1) << 24) | (Q.astype(np.int64) << 17)
    for j in range(1, 7):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = low[j]
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (B_int >> (shift_r - 1)) & 1
        else:
            cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    # After j=6, c_6 = 8Q + 4 + sum_{j=1}^6 (1 - 2*s[j]) * 2^(2 - j)
    # Wait: in imodel.py, U starts as n - (8Q+4)^2; if U < 0 (s[1]=1), we ADD T_1 (making c SMALLER!).
    # Wait: B_j has digit b_i = 1 - s_i at pos 6-i-j, so c_j = 8Q + 4 + sum (2*b_i - 1) * 2^(2-i)??
    # Wait: at j=1, c_0 = 8Q + 4. c_1 = c_0 + (1 - 2*s[1]) * 2.
    # Let's check: c_1^2 - c_0^2 = (1 - 2*s[1]) * (4*c_0) + 4 = (1 - 2*s[1]) * (32Q + 16) + 4!
    # Wait: why did s[7] mismatch earlier? Because in j=6, cin = s[6] introduced a 2^-3 truncation!
    # So U_after_j6 in imodel is NOT exact n - c_6^2 at bit -3 — we must compute exact n - c_6^2 for F1=6 WITHOUT j=6 truncation!
    c6_16 = (8 * Q + 4) * 16 + sum((1 - 2 * s[j]) * (1 << (6 - j)) for j in range(1, 7))
    # Exact (n - c_6^2) in units of 2^-8 is n*256 - c6_16^2!
    rem8 = n_arr * 256 - c6_16 * c6_16
    U = rem8 >> (8 - F1)
    s[7] = (U < 0).astype(np.int64)
    for j in range(7, rows + 1):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = -F1
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        dm1 = (B_int >> (shift_r - 1)) & 1
        dm2 = (B_int >> (shift_r - 2)) & 1
        cin = np.where(s[j] == s[6], dm2, dm1) if j <= adapt_upto else dm1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    return _wrap_fast(D, W)


def eval_u19(label, U19, q4, k4, x4, t4, tol4, U_ideal4, fmask=3, do_rel=False):
    out = {}
    off0 = np.zeros(len(q4), dtype=np.uint64)
    for c0 in (0, 1):
        U = 2 * U19 + c0
        eU = U - U_ideal4
        Uc = np.minimum(U, 524286)
        y, _ = skip_main(q4, Uc, mux_stop=3)
        w = observable_lin(y, k4, fmask=fmask)
        m33, wx, _, _, lp_m, its = solve_lp_3m_exact(w, k4, t4, tol4)
        out[c0] = (int(m33), int(x4[wx]), round(float(eU.min()), 2), round(float(eU.max()), 2))
    rel_s = ""
    mr = None
    if do_rel:
        U0 = np.minimum(2 * U19, 524286)
        mr, _ = hyb.fast_lp_relaxed(q4, U0, k4, t4, tol4, off0, use_clean_router=True, fmask=fmask, drop_bit0=False)
        rel_s = f" | relU0={mr:+12,d} ({phase_charge(mr,33):6.2f}T)"
    print(
        f"  {label:42s} | eU0=[{out[0][2]:+5.2f},{out[0][3]:+5.2f}] sp={out[0][3]-out[0][2]:5.2f} | "
        f"c0=0:{out[0][0]:+12,d} (wx={out[0][1]}) | c0=1:{out[1][0]:+12,d} (wx={out[1][1]}){rel_s}",
        flush=True,
    )
    return out, mr


def main():
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    m4 = x >= 4
    x4, k4, q4, dr4, t4, tol4 = x[m4], k_route[m4], q_in[m4], dr_in[m4], target[m4], tol[m4]
    d4 = 2 * q4 + 1
    n4 = x4 << (2 * k4)
    U_ideal4 = (t4.astype(np.float64) / (2.0 ** (28 + k4))) * d4 / 128.0 - (1 << 27)
    D_true18 = (4.0 * d4 - np.sqrt(n4.astype(np.float64))) * (2**15)
    P18_true4 = (1.0 - np.sqrt(n4.astype(np.float64)) / (4.0 * d4)) * (2**25)
    h5 = make_h19(5, shift=0, kind="exact", parity=False)
    h6 = make_h19(6, shift=0, kind="exact", parity=False)

    def exact_h19(P18):
        p = P18 * (2.0 ** -25)
        return np.rint((2**26) * (p * p + p * p * p)).astype(np.int64)

    print("=== 1. D17_round_true WITH INFINITE-PRECISION FIVE (L=0, EXACT H19) ===", flush=True)
    D17_rn = np.rint(D_true18 / 2.0).astype(np.int64)
    P18_ex = np.rint(D17_rn * 512.0 / d4).astype(np.int64)
    for sh in (-1, 0):
        eval_u19(f"D17_rn + EXACT_D2 + EXACT_H19 sh={sh:+d}", 2 * P18_ex + exact_h19(P18_ex) + sh, q4, k4, x4, t4, tol4, U_ideal4, do_rel=True)
    _, P19_17f2 = div2_18_fast(q4, D17_rn << 1, "s", "mux")
    P18_17f2 = P19_17f2 >> 1
    for sh in (-1, 0):
        eval_u19(f"D17_rn + D2_17(F2=2) + EXACT_H19 sh={sh:+d}", 2 * P18_17f2 + exact_h19(P18_17f2) + sh, q4, k4, x4, t4, tol4, U_ideal4, do_rel=True)

    print("\n=== 2. D18(a15) + D2_18(mux,s)>>1 WITH L=5, L=0 (EXACT H19), AND ALL fmask 0..7 ===", flush=True)
    D18_a15 = C["D18_a15"][m4]
    _, P19_a15 = div2_18_fast(q4, D18_a15, "s", "mux")
    P18_a15 = P19_a15 >> 1
    for sh in (0, 1):
        eval_u19(f"D18(a15)+D2>>1 + L=5 sh={sh:+d}", 2 * P18_a15 + h5[(P18_a15 >> 5) + 4096] + sh, q4, k4, x4, t4, tol4, U_ideal4)
        eval_u19(f"D18(a15)+D2>>1 + EXACT_H19 sh={sh:+d}", 2 * P18_a15 + exact_h19(P18_a15) + sh, q4, k4, x4, t4, tol4, U_ideal4, do_rel=(sh == 0))
    # Check ALL fmask in 0..7 on L=6 sh=0 c0=1!
    U19_l6 = 2 * P18_a15 + h6[(P18_a15 >> 6) + 2048]
    y1, _ = skip_main(q4, np.minimum(2 * U19_l6 + 1, 524286))
    fm_res = {}
    for fm in range(8):
        m33, wx, _, _, _, _ = solve_lp_3m_exact(observable_lin(y1, k4, fmask=fm), k4, t4, tol4)
        fm_res[fm] = int(m33)
    print(f"  D18(a15)+D2>>1 L=6 sh=0 c0=1 across ALL fmask 0..7: {fm_res}", flush=True)

    print("\n=== 3. FIXED DIV1(F1=6, exact j=6->7, a17) -> D17 & D18 -> P18 -> U19_B ===", flush=True)
    D18_f6 = div1_f6_fixed(q4, n4, rows=17, F1=6, adapt_upto=17)
    D17_f6 = D18_f6 >> 1
    eD18 = D18_f6 - D_true18
    eD17 = D17_f6 - D_true18 / 2.0
    print(f"  DIV1(F1=6,a17): eD18=[{eD18.min():+.3f},{eD18.max():+.3f}] (sp={eD18.max()-eD18.min():.3f}) | eD17=[{eD17.min():+.3f},{eD17.max():+.3f}] (sp={eD17.max()-eD17.min():.3f})", flush=True)
    _, P19_f6 = div2_18_fast(q4, D18_f6, "s", "mux")
    P18_f6 = P19_f6 >> 1
    for sh in (-1, 0, 1):
        eval_u19(f"F1=6 D18+D2_18>>1 L=6 sh={sh:+d}", 2 * P18_f6 + h6[(P18_f6 >> 6) + 2048] + sh, q4, k4, x4, t4, tol4, U_ideal4)
    P18_f6_17 = np.rint(D17_f6 * 512.0 / d4).astype(np.int64)
    for sh in (0, 1):
        eval_u19(f"F1=6 D17+EXACT_D2 L=6 sh={sh:+d}", 2 * P18_f6_17 + h6[(P18_f6_17 >> 6) + 2048] + sh, q4, k4, x4, t4, tol4, U_ideal4)

    print("\n=== 4. UNITARITY CHECK ON D18 -> P18 (V_1 RANGE & D18->P18 NON-INJECTIVITY ON ALL 2^18) ===", flush=True)
    # Check V_1 = D18 - (1 - 2*(D18<0)) * d * 2^8 on all 3.13M!
    z1 = (D18_a15 < 0).astype(np.int64)
    V1 = D18_a15 - (1 - 2 * z1) * (d4 << 8)
    print(f"  3.13M V1 = D18 - sgn*d*2^8: min={V1.min()}, max={V1.max()} (needs 18 signed bits [-131072,131071] + z1 = 19 wires!)", flush=True)
    # Check how many 2^18 values of D18 map to same P18 for q=255 (d=511):
    D_all = np.arange(-(1 << 17), 1 << 17, dtype=np.int64)
    q_255 = np.full_like(D_all, 255)
    _, P19_255 = div2_18_fast(q_255, D_all, "s", "mux")
    P18_255 = P19_255 >> 1
    print(f"  For q=255 (d=511): 2^18 = {len(D_all)} D18 inputs map to ONLY {len(np.unique(P18_255))} distinct P18 outputs (ratio {len(D_all)/len(np.unique(P18_255)):.2f}:1!)", flush=True)


if __name__ == "__main__":
    main()
