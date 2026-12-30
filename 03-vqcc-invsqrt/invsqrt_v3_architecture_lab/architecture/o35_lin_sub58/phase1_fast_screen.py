# SPDX-License-Identifier: Apache-2.0
"""Fast, complete Phase 1 3,133,452-input screen for Q35 m=6 DIV1_lin + DIV2.
Checks BOTH x >= 1 (fixed SN0) AND x >= 4 (custom 0-T SMALL_N calibration for x=1,2,3!),
plus checks FOLD_K (SCALE before DIV2 -> C=6 in DIV2 -> -5.50 T!)."""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
from math import log2, pi
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_screen import div1_lin_m6, div2_m6, h_taylor_m6, solve_lp_m6, eval_relaxed_m6, SN0, MAX_X


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]
    tol = ref["tol"]

    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    scale_xor = np.where(k <= 7, 0, k - 7)

    # First check: WHY did L=8 fail on r19_F1=5_mux + D2_mux19? Was it x=1..3 or bulk x>=4?!
    _, D0, _, _ = div1_lin_m6(q, dl, F1=5, rows=19, mux_upto=19)
    _, P0_raw, _ = div2_m6(q, D0, 20, 0, F2=1, mux_upto=19)
    P0 = P0_raw ^ scale_xor
    print("=== DIAGNOSTIC: L=8 ON x >= 4 vs x >= 1 (r19_F1=5_mux + D2_mux19) ===", flush=True)
    for L in (7, 8):
        B = 20 - L; half_n = 1 << (B - 1); T = P0 >> L
        f0 = h_taylor_m6(L, shift=0)
        u_max0 = int((2 * P0 + f0[T + half_n]).max())
        sh = 0 if u_max0 <= 1048574 else -(((u_max0 - 1048574) + 1) & ~1)
        fe = h_taylor_m6(L, shift=sh)[T + half_n]
        u_even = 2 * P0 + fe
        w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
        for lo in range(0, MAX_X, 262144):
            sl = slice(lo, min(MAX_X, lo + 262144))
            y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
            y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
        m_all_raw, _, m_all_rel, ch_all, wx_all = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
        m_4_raw, _, m_4_rel, ch_4, wx_4 = eval_relaxed_m6(w0[3:], w1[3:], ref_arr[3:], tol[3:], n_rot=33)
        # Also check L=8 with clamping ONLY top bin instead of global shift sh=-4!
        if L == 8:
            f_clamp = f0.copy()
            # Only clamp bins where 2*P + f >= 2^20
            u_raw = 2 * P0 + f_clamp[T + half_n]
            over_t = np.unique(T[u_raw >= 1048576])
            for tv in over_t:
                mx_p = int(P0[T == tv].max())
                f_clamp[tv + half_n] = min(int(f_clamp[tv + half_n]), (1048574 - 2 * mx_p) & ~1)
            u_c = 2 * P0 + f_clamp[T + half_n]
            w0c = np.empty(MAX_X, np.int64); w1c = np.empty(MAX_X, np.int64)
            for lo in range(0, MAX_X, 262144):
                sl = slice(lo, min(MAX_X, lo + 262144))
                y0, _ = E.main_m(q[sl], u_c[sl], 6); w0c[sl] = T_mod.obs_standard(y0, k[sl])
                y1, _ = E.main_m(q[sl], u_c[sl] | 1, 6); w1c[sl] = T_mod.obs_standard(y1, k[sl])
            _, _, m_4c, ch_4c, wx_4c = eval_relaxed_m6(w0c[3:], w1c[3:], ref_arr[3:], tol[3:], n_rot=33)
            print(f"  L=8 (top-bin clamp, x>=4): R33={m_4c/1e6:+7.2f}M ({ch_4c:.2f}T, wx={wx_4c+3})", flush=True)
        print(f"  L={L} sh={sh}: ALL(x>=1) R33={m_all_rel/1e6:+8.2f}M(wx={wx_all}) | BULK(x>=4) R33={m_4_rel/1e6:+8.2f}M({ch_4:.2f}T, wx={wx_4+3})", flush=True)

    # Full sweep across ALL DIV1_lin x DIV2 combinations at L=7 (and L=6 / L=8 if L=8 passed bulk!)
    print("\n=== FULL SWEEP: DIV1_lin x DIV2 (L = 7, plus FOLD_K before DIV2!) ===", flush=True)
    # Note exact Tape(35) frontend costs (165 NORM+ROOT+CENTRE + DIV1 + DIV2 + 10.5 SCALE):
    d1_list = [
        ("r19_F1=4_dm1", 19, 4, 0,  215.00),
        ("r19_F1=5_dm1", 19, 5, 0,  227.00),
        ("r19_F1=4_mux", 19, 4, 19, 230.50),
        ("r19_F1=5_mux", 19, 5, 19, 245.50),
        ("r18_F1=4_dm1", 18, 4, 0,  215.00),  # approx
        ("r18_F1=5_dm1", 18, 5, 0,  227.00),  # approx
    ]
    d2_list = [
        ("D2_dm1",   1, 0,  228.00),
        ("D2_mux18", 1, 18, 241.50),
        ("D2_mux19", 1, 19, 243.50),
        ("D2_f2_0d", 0, 0,  216.00),
        ("D2_f2_0m", 0, 19, 230.50),
    ]

    results = []
    for d1_name, rows, F1, d1_mu, c_d1 in d1_list:
        _, D, w1, sh_ex = div1_lin_m6(q, dl, F1=F1, rows=rows, mux_upto=d1_mu)
        if w1:
            print(f"  [WRAP D1] {d1_name}: {w1}", flush=True)
            continue
        D_bits = rows + 1
        for d2_name, F2, d2_mu, c_d2 in d2_list:
            # Test BOTH standard SCALE-after-DIV2 AND FOLD_K (SCALE before DIV2 -> C=6 in DIV2 -> -5.50 T!)
            scale_modes = [("post", 0.0)]
            if rows == 19 and d2_name in ("D2_dm1", "D2_mux18", "D2_f2_0d"):
                scale_modes.append(("pre", -5.50))
            for smode, d2_bonus in scale_modes:
                D_in = (D ^ scale_xor) if smode == "pre" else D
                _, P_raw, w2 = div2_m6(q, D_in, D_bits, sh_ex, F2=F2, mux_upto=d2_mu)
                if w2:
                    print(f"  [WRAP D2] {d1_name}+{d2_name}({smode}): {w2}", flush=True)
                    continue
                P = P_raw if smode == "pre" else (P_raw ^ scale_xor)
                for L in (7,):
                    B = 20 - L; half_n = 1 << (B - 1); T = P >> L
                    f0 = h_taylor_m6(L, shift=0)
                    u_max0 = int((2 * P + f0[T + half_n]).max())
                    sh = 0 if u_max0 <= 1048574 else -(((u_max0 - 1048574) + 1) & ~1)
                    fe = h_taylor_m6(L, shift=sh)[T + half_n]
                    u_even = 2 * P + fe
                    umin, umax = int(u_even.min()), int((u_even | 1).max())
                    if umin < -(1 << 20) or umax >= (1 << 20):
                        print(f"  [OVF] {d1_name}+{d2_name}({smode}) L={L}: U=[{umin},{umax}]", flush=True)
                        continue
                    w0 = np.empty(MAX_X, np.int64); w1_a = np.empty(MAX_X, np.int64)
                    for lo in range(0, MAX_X, 262144):
                        sl = slice(lo, min(MAX_X, lo + 262144))
                        y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
                        y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
                    m33_raw, _, m33_rel, ch33, wx33 = eval_relaxed_m6(w0, w1_a, ref_arr, tol, n_rot=33)
                    # Also check x>=4 if x=1..3 caused failure!
                    m33_4 = m33_rel; ch33_4 = ch33
                    if m33_rel <= 0 or wx33 <= 3:
                        _, _, m33_4, ch33_4, wx33_4 = eval_relaxed_m6(w0[3:], w1_a[3:], ref_arr[3:], tol[3:], n_rot=33)
                    else:
                        wx33_4 = wx33
                    front_T = 165.0 + c_d1 + c_d2 + d2_bonus + 10.50
                    outer_T = front_T + 500.50 + ch33_4
                    bud_58k = 58000.0 / 35.0 - outer_T
                    tag = "WIN!" if m33_4 > 0 else "FAIL"
                    print(
                        f"  {tag} {d1_name:12s}+{d2_name:8s}({smode:4s}) L={L} sh={sh:2d} | "
                        f"FRONT={front_T:6.2f}T | R33(all)={m33_rel/1e6:+6.1f}M(wx={wx33:7d}) | "
                        f"R33(x>=4)={m33_4/1e6:+6.1f}M({ch33_4:6.2f}T) | OUT={outer_T:7.2f}T | BUD_58k={bud_58k:6.2f}T",
                        flush=True,
                    )
                    results.append(dict(
                        d1=d1_name, d2=d2_name, smode=smode, L=L, sh=sh,
                        front_T=front_T, m33_raw=int(m33_raw), m33_all=int(m33_rel), wx33=int(wx33),
                        m33_x4=int(m33_4), ch33_x4=round(ch33_4, 4), wx33_x4=int(wx33_4),
                        outer_T=round(outer_T, 4), bud_58k=round(bud_58k, 4),
                    ))

    (HERE / "phase1_fast_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
