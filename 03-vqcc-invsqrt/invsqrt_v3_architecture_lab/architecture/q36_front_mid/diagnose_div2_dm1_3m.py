# SPDX-License-Identifier: Apache-2.0
"""20-second diagnostic of SUPER-WEAPON #1 (DIV2_dm1, -14.00 T!) on ALL 3,133,452 inputs:
  1. Exact 3.13M relaxed LP margin of a15_dm1, a16_dm1, a17_dm1 on ALL x >= 16 (3,133,437 inputs!)
     and on ALL 3,133,452 inputs!
  2. Exact error breakdown of x = 1..15 under DIV2_dm1!
  3. Sweep ALL CODE = (0, c8, c9) for c8 in 0..7, c9 in 0..7 (0.00 T CNOTs in FOLD_K!) on x = 1..63!
  4. Test physical CNOT taps on a15_dm1 / a16_dm1 / a17_dm1 if x >= 16 passes 3.13M!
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
from sweep_m7_telescoping import div1_m7_param, solve_greedy_gf2_fast
from screen_q36_mega_wins import build_h_custom
from probe_div2_dm1_and_l8 import div2_m7_center
from run_fast_lut_3m import apply_delta_lut, fast_lp_3m
from verify_m7_taps_3m import m7_taps_matrix, eval_taps_selected


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy()
    tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    h7 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8 = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)
    H7 = (h7 & ~1) >> 1
    H8 = (h8 & ~1) >> 1

    print("=== 1. EXACT 3,133,452-INPUT CHECK OF DIV2_dm1 (-14.0 T!) ON x>=16 AND x=1..15 ===", flush=True)
    for au in (15, 16, 17):
        for j10, j11, ei in [("z10", "v0", False), ("z10", "1-z11", True)]:
            P_arr = np.empty(N_FULL, dtype=np.int32)
            D_raw_64 = None
            wr_all = 0
            for lo in range(0, N_FULL, 524288):
                hi = min(lo + 524288, N_FULL)
                s1, _, w1 = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
                assert w1 == 0
                D_raw = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64))
                if lo == 0:
                    D_raw_64 = D_raw[:64].copy()
                D_c = D_raw ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
                _, P_c, w2 = div2_m7_center(q_all[lo:hi].astype(np.int64), D_c, mux_upto=11, j10=j10, j11=j11, ext_inv=ei)
                if w2 > 0:
                    wr_all = w2; break
                P_arr[lo:hi] = P_c
            if wr_all > 0:
                print(f"  [WRAP] a{au}_dm1 ({j10},{j11},{ei}): wraps={wr_all}")
                continue
            # Evaluate L=7 across ALL 3.13M!
            u_even = np.empty(N_FULL, dtype=np.int32)
            old = np.empty(N_FULL, dtype=np.uint8)
            w0 = np.empty(N_FULL, dtype=np.int64)
            w1 = np.empty(N_FULL, dtype=np.int64)
            for lo in range(0, N_FULL, 524288):
                hi = min(lo + 524288, N_FULL)
                p = P_arr[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
                ue = 2 * p + 2 * H7[(p >> 7) + 2048]
                u_even[lo:hi] = ue; old[lo:hi] = (p >> 7) & 1
                y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
                w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
            # Check x >= 16!
            m16, wx16, d16, b16 = fast_lp_3m(w0[15:], w1[15:], e0[15:], e1[15:], tol_arr[15:])
            wx16 += 15
            # Check how x=1..15 look under (d16, b16)!
            v0_15 = e0[:15] + apply_delta_lut(w0[:15], d16) + b16
            v1_15 = e1[:15] + apply_delta_lut(w1[:15], d16) + b16
            sl_15 = np.maximum(tol_arr[:15] - np.abs(v0_15), tol_arr[:15] - np.abs(v1_15))
            bad15 = [(x + 1, int(k_all[x]), int(sl_15[x] // 10**6)) for x in range(15) if sl_15[x] <= 0]
            print(f"  a{au}_dm1 ({j10:5s},{j11:5s},{str(ei):5s}) | 3.13M x>=16 rel={m16/1e6:+7.2f}M (wx={wx16:7d},k={int(k_all[wx16-1])}) | bad x<=15: {bad15}", flush=True)

            # If x >= 16 passes, check physical CNOT taps on x >= 16 AND check CODE=(0,c8,c9) for x<=63!
            if m16 > 1e7:
                # Check ALL c8, c9 in 0..7 on x=1..63 under (d16, b16)!
                ok_c8 = []
                for c8 in range(8):
                    idx8 = np.array([0, 1, 2] + list(range(15, 63)), dtype=np.int64)
                    Dc = D_raw_64[idx8] ^ c8
                    _, Pc, w2c = div2_m7_center(q_all[idx8].astype(np.int64), Dc, mux_upto=11, j10=j10, j11=j11, ext_inv=ei)
                    if w2c: continue
                    ue = 2 * Pc + 2 * H7[(Pc >> 7) + 2048]
                    y0, _ = m7_main(q_all[idx8].astype(np.int64), ue); y1, _ = m7_main(q_all[idx8].astype(np.int64), ue | 1)
                    wa = observable(y0, k_all[idx8].astype(np.int64)); wb = observable(y1, k_all[idx8].astype(np.int64))
                    ea = ((wa.astype(np.uint64) << 28) - ref_arr[idx8]).view(np.int64) + apply_delta_lut(wa, d16) + b16
                    eb = ((wb.astype(np.uint64) << 28) - ref_arr[idx8]).view(np.int64) + apply_delta_lut(wb, d16) + b16
                    sl = np.maximum(tol_arr[idx8] - np.abs(ea), tol_arr[idx8] - np.abs(eb))
                    if sl.min() > 0:
                        ok_c8.append((c8, int(sl.min() // 10**6)))
                ok_c9 = []
                for c9 in range(8):
                    idx9 = np.arange(3, 15, dtype=np.int64)
                    Dc = D_raw_64[idx9] ^ c9
                    _, Pc, w2c = div2_m7_center(q_all[idx9].astype(np.int64), Dc, mux_upto=11, j10=j10, j11=j11, ext_inv=ei)
                    if w2c: continue
                    ue = 2 * Pc + 2 * H7[(Pc >> 7) + 2048]
                    y0, _ = m7_main(q_all[idx9].astype(np.int64), ue); y1, _ = m7_main(q_all[idx9].astype(np.int64), ue | 1)
                    wa = observable(y0, k_all[idx9].astype(np.int64)); wb = observable(y1, k_all[idx9].astype(np.int64))
                    ea = ((wa.astype(np.uint64) << 28) - ref_arr[idx9]).view(np.int64) + apply_delta_lut(wa, d16) + b16
                    eb = ((wb.astype(np.uint64) << 28) - ref_arr[idx9]).view(np.int64) + apply_delta_lut(wb, d16) + b16
                    sl = np.maximum(tol_arr[idx9] - np.abs(ea), tol_arr[idx9] - np.abs(eb))
                    if sl.min() > 0:
                        ok_c9.append((c9, int(sl.min() // 10**6)))
                print(f"    CODE sweep (under d16): passing c8={ok_c8}, passing c9={ok_c9}!", flush=True)
                # Also check 3-round greedy physical taps on ALL x >= 16!
                d_cur, b_cur = d16.copy(), b16
                best_m = -10**18; best_t = 0
                for rd in range(3):
                    v0 = e0[15:] + apply_delta_lut(w0[15:], d_cur) + b_cur
                    v1 = e1[15:] + apply_delta_lut(w1[15:], d_cur) + b_cur
                    sl0 = tol_arr[15:] - np.abs(v0); sl1 = tol_arr[15:] - np.abs(v1)
                    both = np.array([sl0, sl1])
                    mins = np.minimum(sl0, sl1); lim = int(np.maximum(sl0, sl1).min())
                    ix = np.flatnonzero(mins < lim)
                    order = np.argsort(mins[ix])[:3500]
                    ix_ord = ix[order]
                    keys, A_mat = m7_taps_matrix(q_all[15 + ix_ord], u_even[15 + ix_ord], k_all[15 + ix_ord])
                    target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8) ^ old[15 + ix_ord]
                    s_mask, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix_ord], old[15 + ix_ord], seed=2026 + rd * 13)
                    used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
                    decision = old[15:].astype(np.int64).copy()
                    for lo in range(0, N_FULL - 15, 524288):
                        hi = min(lo + 524288, N_FULL - 15)
                        decision[lo:hi] ^= eval_taps_selected(q_all[15+lo:15+hi], u_even[15+lo:15+hi], k_all[15+lo:15+hi], used_keys)
                    wf = np.where(decision, w1[15:], w0[15:]); ef = np.where(decision, e1[15:], e0[15:])
                    mf, wxf, d_cur, b_cur = fast_lp_3m(wf, wf, ef, ef, tol_arr[15:], d_warm=d_cur, bias_warm=b_cur)
                    if mf > best_m: best_m = mf; best_t = len(used_keys)
                print(f"    PHYSICAL TAPS (x>=16, 3 rounds): PHYS={best_m:10,d} | ph={phase_cost(best_m):6.2f} T | taps={best_t}", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
