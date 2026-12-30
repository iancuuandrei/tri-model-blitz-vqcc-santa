# SPDX-License-Identifier: Apache-2.0
"""Test the 6 zero-cost SCALE_fwd encodings (k=8 -> ^a, k=9 -> ^b) on our MEGA frontends!
Especially checking if x=15 (k=9) was the ONLY thing blocking:
  - F1=5 D1_dm1 + F2=1 D2_dm1 (~707 T frontend!! -55 T vs 761.75 T!!)
  - F1=4 sym_s  + F2=1 D2_dm1 (~706 T frontend!! -56 T vs 761.75 T!!)
  - F1=5 D1_adapt_all + F2=1 D2_dm1 (PURE L=8 at ~745 T!!)
  - F1=5 D1_sym_1ms   + F2=0 D2_s_mux (~736 T!!)
  - F1=4 s_to16 + F2=1 base (~720 T!!)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, test_centered as T, full_domain_verify as FD
from short_parity import objective, N
from verify_full_domain_taps import SN0, BASE_CFG
from screen_winners import div1_ext, eval_curve_clean
from screen_track_ab import div2_gen


def p_from_z2_enc(z2, k, a8=1, b9=2):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    P ^= np.where(k == 8, a8, np.where(k == 9, b9, 0))
    return P


def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    base_delta = BASE_CFG["delta"]

    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = SN0[i]
    c_all = (2 * q_all + 1) * 8.0
    t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
    dp2_all = 2.0 * (p_all - (1 << 26) * t_all)
    idx = np.unique(np.concatenate([
        np.arange(0, 2048, dtype=np.int64),
        np.argpartition(dp2_all, 15000)[:15000],
        np.argpartition(-dp2_all, 15000)[:15000],
        np.argpartition(-np.abs(p_all), 15000)[:15000],
        np.arange(0, N, 53, dtype=np.int64),
    ]))
    xs_p = idx + 1; ref = base["ref"][idx]; tol = base["tol"][idx]
    kp, _, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=SN0)
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)

    cands = [
        ("F1=5 D1_dm1 + F2=1 D2_dm1 (~707T!)",     5, "1", "s",     "dm1",        1, "dm1"),
        ("F1=4 sym_s  + F2=1 D2_dm1 (~706T!)",     4, "s", "sym_s", "sym_s",      1, "dm1"),
        ("F1=4 s_to16 + F2=1 base   (~720T!)",     4, "s", "sym_s", "sym_s_to16", 1, "baseline"),
        ("F1=5 D1_adapt_to12 + D2_dm1 (~724T!)",   5, "1", "s",     "adapt_to12", 1, "dm1"),
        ("F1=5 D1_adapt_to14 + D2_dm1 (~734T!)",   5, "1", "s",     "adapt_to14", 1, "dm1"),
        ("F1=5 D1_sym_1ms + D2_dm1 (~744T!)",      5, "1", "s",     "sym_1ms",    1, "dm1"),
        ("F1=5 D1_adapt_all + D2_dm1 (~746T!)",    5, "1", "s",     "adapt_all",  1, "dm1"),
        ("F1=5 D1_sym_1ms + F2=0 smux (~736T!)",   5, "1", "s",     "sym_1ms",    0, "s_mux"),
        ("F1=5 j6_1 + F2=1 D2_dm1 (~744T!)",       5, "1", "s",     "adapt",      1, "dm1"),
        ("F1=5 D1_dm1 + F2=1 base (~728T!)",       5, "1", "s",     "dm1",        1, "baseline"),
        ("F1=4 sym_s  + F2=1 base (~724T!)",       4, "s", "sym_s", "sym_s",      1, "baseline"),
    ]

    for name, f1, j6m, j7m, tm, f2, d2m in cands:
        s1, _, w1 = div1_ext(qp, drp, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_gen(qp, D, F2=f2, mode=d2m)
        assert w1 == 0 and w2 == 0
        print(f"\n=== {name} ===", flush=True)
        # Also test P_raw WITHOUT scale encoding (a8=0, b9=0) to see the pure x>=64 ceiling!
        for a8, b9 in [(0, 0), (1, 2), (1, 3), (3, 1), (3, 2)]:
            P_v = p_from_z2_enc(z2, kp, a8=a8, b9=b9)
            _, _, _, m6, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=6, cubic_name="4q_2and")
            _, _, _, m7, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=7, cubic_name="4q_2and")
            _, _, _, m8e, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=8, cubic_name="exact")
            lbl = "NO_SCALE(0,0)" if (a8, b9) == (0, 0) else f"ENC(k8=^{a8},k9=^{b9})"
            p6 = f"{objective(m6):6.2f}" if m6 > 0 else "  FAIL"
            p7 = f"{objective(m7):6.2f}" if m7 > 0 else "  FAIL"
            p8 = f"{objective(m8e):6.2f}" if m8e > 0 else "  FAIL"
            print(f"  {lbl:16s} | L6: {m6:11.0f} ({p6}) | L7: {m7:11.0f} ({p7}) | L8_ex: {m8e:11.0f} ({p8})", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
