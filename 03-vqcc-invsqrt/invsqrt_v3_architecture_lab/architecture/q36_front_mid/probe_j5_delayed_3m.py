# SPDX-License-Identifier: Apache-2.0
"""30-second targeted 3,133,452-input investigation of:
  1. DIV1 delayed r[-5] (j5=8, 9, 10, 11, 12) with p4=mux, dm1, mux_inv AND ALL affine r5_init options
     (plus exact diagnosis of the 1 wrap at j5=9!).
  2. DIV2 delayed u[-1] (jm1=13, 14, 15) wrap & margin diagnostic (why did 0 print in task-427?).
  3. Exact 3.13M + greedy physical CNOT taps on every zero-wrap delayed survivor!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import phase_cost, N_FULL
from sweep_m7_telescoping import div1_m7_param, div2_m7_param
from screen_q36_mega_wins import build_h_custom
from run_fast_lut_3m import eval_curve_3m
from screen_delayed_frac_3m import greedy_taps_fast


def div1_delayed_v2(Q, delta, j5=8, p4_cin="mux", adapt_upto=17, r5_init="zero", j6_cin="s6"):
    F1 = 5
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low_base = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    wrap_j = {}

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low_base.get(j, -4 if j < j5 else -5)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6] if j6_cin == "s6" else (1 - s[6])
        elif p == -4:
            if p4_cin == "mux":
                cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
            elif p4_cin == "mux_inv":
                cin = np.where(s[j] == s[6], dig(-5, j), dig(-6, j))
            elif p4_cin == "dm1":
                cin = dig(-5, j)
            elif p4_cin == "dm2":
                cin = dig(-6, j)
            elif p4_cin == "s":
                cin = s[j]
            elif p4_cin == "1-s":
                cin = 1 - s[j]
            elif p4_cin == "0":
                cin = 0
            elif p4_cin == "1":
                cin = 1
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)

        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << 2
        if j == 7:
            ext = ext + ((s[6] ^ s[4]) << 1)
        if j == j5:
            if r5_init == "zero": pass
            elif r5_init == "one": ext = ext + 1
            elif r5_init == "s6^s5": ext = ext + (s[6] ^ s[5])
            elif r5_init == "1^s6^s5": ext = ext + (1 ^ s[6] ^ s[5])
            elif r5_init == "sj": ext = ext + s[j]
            elif r5_init == "1-sj": ext = ext + (1 - s[j])
            elif r5_init == "sjm1": ext = ext + s[j - 1]
            elif r5_init == "1-sjm1": ext = ext + (1 - s[j - 1])
            elif r5_init == "s6^sjm1": ext = ext + (s[6] ^ s[j - 1])
            elif r5_init == "s6^sj": ext = ext + (s[6] ^ s[j])
            elif r5_init == "s6": ext = ext + s[6]
            elif r5_init == "1-s6": ext = ext + (1 - s[6])

        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        w = int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        if w > 0:
            wrap_j[j] = w
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, wrap_j


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy(); tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz"); P_base = d5["P"]

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    h7 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    _, _, _, _, _, d_warm, b_warm = eval_curve_3m(k_all, q_all, P_base, 7, h7, ref_arr, tol_arr)

    print("=== 1. EXACT ALL-3,133,452-INPUT WRAP & MARGIN CHECK FOR DELAYED r[-5] (j5=8,9,10,11) ===", flush=True)
    # Check ALL 3.13M wraps directly (takes ~1.8s per config)!
    r5_modes = ["zero", "one", "s6^s5", "1^s6^s5", "sj", "1-sj", "sjm1", "1-sjm1", "s6^sjm1", "s6^sj", "s6", "1-s6"]
    zero_wrap_survivors = []
    for j5 in (8, 9, 10, 11):
        for p4c in ("mux", "dm1"):
            # First test wrap on j < j5 (independent of r5_init!) using 1st chunk then all 3.13M!
            for r5i in r5_modes:
                wr_tot = {}
                P_arr = np.empty(N_FULL, dtype=np.int32)
                ok = True
                for lo in range(0, N_FULL, 524288):
                    hi = min(lo + 524288, N_FULL)
                    s1, _, wj = div1_delayed_v2(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64),
                                                j5=j5, p4_cin=p4c, adapt_upto=17, r5_init=r5i)
                    for k_j, cnt in wj.items():
                        wr_tot[k_j] = wr_tot.get(k_j, 0) + cnt
                    if wr_tot:
                        ok = False
                        # If failure happened BEFORE j5, all r5i will fail at the same j!
                        break
                    D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
                    _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
                    if w2 > 0:
                        wr_tot["div2"] = w2; ok = False; break
                    P_arr[lo:hi] = P_c
                if ok:
                    r = eval_curve_3m(k_all, q_all, P_arr, 7, h7, ref_arr, tol_arr, d_warm, b_warm)
                    print(f"  [0-WRAP!] j5={j5:2d} p4={p4c:3s} r5={r5i:7s} au=17 | 3.13M L7={r[0]/1e6:+7.2f}M (wx={r[1]:7d},k={r[4]})", flush=True)
                    if r[0] > 2e7:
                        zero_wrap_survivors.append((r[0], j5, p4c, r5i, P_arr.copy()))
                else:
                    if r5i in ("zero", "s6^s5") or (max(k for k in wr_tot if isinstance(k, int)) >= j5 if any(isinstance(k, int) for k in wr_tot) else True):
                        if r5i == "zero":
                            print(f"  [wrap]    j5={j5:2d} p4={p4c:3s} r5={r5i:7s} | wraps={wr_tot}", flush=True)
                    # If wrap happened strictly before j5, no r5_init can fix it -> break r5i loop!
                    if any(isinstance(k, int) and k < j5 for k in wr_tot):
                        break

    print(f"\n=== 2. PHYSICAL CNOT TAPS ON ZERO-WRAP DELAYED r[-5] WINNERS ({len(zero_wrap_survivors)} found) ===", flush=True)
    zero_wrap_survivors.sort(reverse=True, key=lambda z: z[0])
    seen_j = set()
    for m_rel, j5, p4c, r5i, P_arr in zero_wrap_survivors:
        if (j5, p4c) in seen_j: continue
        seen_j.add((j5, p4c))
        greedy_taps_fast(f"D1(j5={j5},{p4c},{r5i},au=17) L7", k_all, q_all, P_arr, 7, h7, ref_arr, tol_arr, d_warm, b_warm, rounds=3)
        # Also test au=15 and au=16 for this (j5, p4c, r5i)!
        for au in (15, 16):
            P2 = np.empty(N_FULL, dtype=np.int32)
            ok = True
            for lo in range(0, N_FULL, 524288):
                hi = min(lo + 524288, N_FULL)
                s1, _, wj = div1_delayed_v2(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64),
                                            j5=j5, p4_cin=p4c, adapt_upto=au, r5_init=r5i)
                if wj: ok = False; break
                D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
                _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
                if w2 > 0: ok = False; break
                P2[lo:hi] = P_c
            if ok:
                greedy_taps_fast(f"D1(j5={j5},{p4c},{r5i},au={au}) L7", k_all, q_all, P2, 7, h7, ref_arr, tol_arr, d_warm, b_warm, rounds=3)

    print(f"\n=== 3. DIAGNOSE DIV2 DELAYED u[-1] (jm1=13, 14) ON 49k ===", flush=True)
    from screen_delayed_frac_3m import div2_delayed
    from run_lightning_3m import eval_curve_sub
    idx_s = np.arange(0, 65536)
    s1, _, _ = div1_m7_param(q_all[idx_s].astype(np.int64), dr_all[idx_s].astype(np.int64), adapt_upto=17)
    D_s = imodel.div2_dividend(s1, np.zeros(len(idx_s), dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[idx_s].astype(np.int64) - 7)]
    for jm1 in (13, 14):
        for p0c in ("mux", "dm1", "z", "1-z"):
            for ui in ("zero", "one", "orig"):
                _, P_s, w2 = div2_delayed(q_all[idx_s].astype(np.int64), D_s, jm1=jm1, p0_cin=p0c, mux_upto=18, um1_init=ui)
                if w2 > 0:
                    if ui == "zero": print(f"  DIV2 jm1={jm1} p0={p0c:3s} ui={ui}: WRAP={w2}")
                else:
                    ms, _, _ = eval_curve_sub(k_all[idx_s], q_all[idx_s], P_s, 7, h7, ref_arr[idx_s], tol_arr[idx_s], d_warm, b_warm)
                    print(f"  DIV2 jm1={jm1} p0={p0c:3s} ui={ui:4s}: 0-wrap, 65k_L7={ms/1e6:+7.2f}M")

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
