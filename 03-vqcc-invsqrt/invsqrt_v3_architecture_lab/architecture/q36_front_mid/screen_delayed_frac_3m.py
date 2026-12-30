# SPDX-License-Identifier: Apache-2.0
"""FIRST-PRINCIPLES BREAKTHROUGH SCREEN: Delayed Fractional-Wire Allocation in DIV1 & DIV2 on Q=36 m=7!
  1. DIV1: delay r[-5] allocation from j=7 to j5 in {8..17} (p=-4 for j=7..j5-1, p=-5 for j=j5..17),
     with optional p=-3 at j=7 (delaying r[-4] too!) and centered cin modes on p=-4 rows!
     Each delayed row saves ~3.5-5.0 T (shorter row + C_rev:5->6 + skipped restore_bundle)!
  2. DIV2: delay u[-1] allocation from j=12 to jm1 in {13..18} (p=0 for j=12..jm1-1, p=-1 for j=jm1..18),
     with centered cin modes on p=0 rows!
     Each delayed row saves ~3.0-4.5 T (shorter row + no mux + skipped DIV2_LOW)!
  3. 2-stage: 54k killer set (~0.06s/cand) -> EXACT ALL-3,133,452-INPUT + 3-round greedy PHYSICAL CNOT TAPS!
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
from sweep_m7_telescoping import div1_m7_param, div2_m7_param, solve_greedy_gf2_fast
from screen_q36_mega_wins import build_h_custom
from run_fast_lut_3m import apply_delta_lut, fast_lp_3m, eval_curve_3m
from run_lightning_3m import eval_curve_sub
from verify_m7_taps_3m import m7_taps_matrix, eval_taps_selected


def div1_delayed(Q, delta, j5=7, j4=7, p4_cin="mux", adapt_upto=17, r5_init="zero"):
    """Exact m=7 DIV1 where r[-4] is allocated at j=j4 and r[-5] is allocated at j=j5!
    For j < j4 (j>=7): p=-3; for j4 <= j < j5: p=-4; for j >= j5: p=-5.
    """
    F1 = 5
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low_base = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        if j in low_base:
            p = low_base[j]
        elif j < j4:
            p = -3
        elif j < j5:
            p = -4
        else:
            p = -5
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif p == -3:
            if p4_cin == "mux":
                cin = np.where(s[j] == s[6], dig(-5, j), dig(-4, j))
            elif p4_cin == "dm1":
                cin = dig(-4, j)
            elif p4_cin == "s":
                cin = s[j]
            else:
                cin = 1 - s[j]
        elif p == -4:
            if p4_cin == "mux":
                cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
            elif p4_cin == "dm1":
                cin = dig(-5, j)
            elif p4_cin == "s":
                cin = s[j]
            else:
                cin = 1 - s[j]
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)

        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << 2
        if j == j4:
            ext = ext + ((s[6] ^ s[4]) << 1)
        if j == j5:
            if r5_init == "orig":
                ext = ext + (s[6] ^ s[5])
            elif r5_init == "one":
                ext = ext + 1
            elif r5_init == "sj":
                ext = ext + s[j]
            elif r5_init == "zero":
                pass
        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        w = int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        if w > 0:
            return None, None, w
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, 0


def div2_delayed(Q, D, jm1=12, p0_cin="mux", mux_upto=18, um1_init="zero"):
    """Exact m=7 DIV2 where u[-1] is allocated at j=jm1 (p=0 for j=10..jm1-1, p=-1 for j=jm1..18)."""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}

    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 19):
        if j <= 9: p = 9 - j
        elif j < jm1: p = 0
        else: p = -1
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[10]
        elif j == 11: cin = dig(-1, 11)
        elif p == 0:
            if p0_cin == "mux":
                cin = np.where(z[j] == 1, dig(-1, j), dig(-2, j))
            elif p0_cin == "dm1":
                cin = dig(-1, j)
            elif p0_cin == "z":
                cin = z[j]
            else:
                cin = 1 - z[j]
        elif j <= mux_upto:
            cin = np.where(z[j] == 1, dig(-2, j), dig(-3, j))
        else:
            cin = dig(-2, j)
        ext = 0
        if j == jm1:
            if um1_init == "orig":
                ext = z[11] ^ (Q & 1)
            elif um1_init == "one":
                ext = 1
            elif um1_init == "zj":
                ext = z[j]
            elif um1_init == "zero":
                pass
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        w = int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        if w > 0:
            return None, None, w
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, 0


def greedy_taps_fast(name, k_all, q_all, P_all, L, h, ref_arr, tol_arr, d_warm, b_warm, rounds=3):
    t0 = time.perf_counter()
    B = 19 - L; half = 1 << (B - 1); H = (h & ~1) >> 1
    u_even = np.empty(N_FULL, dtype=np.int32); old = np.empty(N_FULL, dtype=np.uint8)
    w0 = np.empty(N_FULL, dtype=np.int64); w1 = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        p = P_all[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H[(p >> L) + half]
        u_even[lo:hi] = ue; old[lo:hi] = (p >> L) & 1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    m_rel, wx_rel, d_cur, b_cur = fast_lp_3m(w0, w1, e0, e1, tol_arr, d_warm=d_warm, bias_warm=b_warm)
    if m_rel <= 0:
        print(f"  [3M-FL] {name:38s} | 3.13M rel={m_rel/1e6:+7.2f}M (wx={wx_rel})", flush=True)
        return m_rel, -10**18
    best_m = -10**18; best_t = 0; best_wx = -1
    for rd in range(rounds):
        v0 = e0 + apply_delta_lut(w0, d_cur) + b_cur
        v1 = e1 + apply_delta_lut(w1, d_cur) + b_cur
        sl0 = tol_arr - np.abs(v0); sl1 = tol_arr - np.abs(v1)
        both = np.array([sl0, sl1])
        mins = np.minimum(sl0, sl1); lim = int(np.maximum(sl0, sl1).min())
        ix = np.flatnonzero(mins < lim)
        order = np.argsort(mins[ix])[:3500]
        ix_ord = ix[order]
        keys, A_mat = m7_taps_matrix(q_all[ix_ord], u_even[ix_ord], k_all[ix_ord])
        target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8) ^ old[ix_ord]
        s_mask, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix_ord], old[ix_ord], seed=2026 + rd * 17)
        used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.astype(np.int64).copy()
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used_keys)
        wf = np.where(decision, w1, w0); ef = np.where(decision, e1, e0)
        mf, wxf, d_cur, b_cur = fast_lp_3m(wf, wf, ef, ef, tol_arr, d_warm=d_cur, bias_warm=b_cur)
        if mf > best_m: best_m = mf; best_t = len(used_keys); best_wx = wxf
    print(f"  [{'PASS!' if best_m>0 else 'T_FL '}] {name:38s} | rel={m_rel/1e6:5.2f}M -> PHYS={best_m:10,d} (wx={best_wx:7d}) | ph={phase_cost(best_m):6.2f} T | taps={best_t:2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m_rel, best_m


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy(); tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz"); P_base = d5["P"]

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    h7 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8 = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)
    _, _, _, _, _, d_warm, b_warm = eval_curve_3m(k_all, q_all, P_base, 7, h7, ref_arr, tol_arr)

    rng = np.random.default_rng(77)
    idx_s = np.unique(np.r_[np.arange(0, 4096), rng.integers(0, N_FULL, 45000)])
    k_s = k_all[idx_s]; q_s = q_all[idx_s]; dr_s = dr_all[idx_s]
    ref_s = ref_arr[idx_s]; tol_s = tol_arr[idx_s]

    print("=== 1. DIV1 DELAYED r[-5] (AND r[-4]) ALLOCATION SCREEN (49k -> EXACT 3.13M!) ===", flush=True)
    d1_winners = []
    for j4, j5 in [(7,8),(7,9),(7,10),(7,11),(7,12),(7,13),(7,14),(7,15),(7,16),(8,8),(8,9),(8,10),(8,11),(8,12),(9,9),(9,11)]:
        for p4c in ("dm1", "mux", "s"):
            for au in (15, 17):
                for r5i in ("zero", "one", "orig"):
                    s1, _, w1 = div1_delayed(q_s.astype(np.int64), dr_s.astype(np.int64), j5=j5, j4=j4, p4_cin=p4c, adapt_upto=au, r5_init=r5i)
                    if w1 > 0: continue
                    D_s = imodel.div2_dividend(s1, np.zeros(len(idx_s), dtype=np.int64)) ^ code_arr[np.maximum(0, k_s.astype(np.int64) - 7)]
                    _, P_s, w2 = div2_m7_param(q_s.astype(np.int64), D_s, mux_upto=18)
                    if w2 > 0: continue
                    m7s, _, _ = eval_curve_sub(k_s, q_s, P_s, 7, h7, ref_s, tol_s, d_warm, b_warm)
                    if m7s > 2e7:
                        est_save = (j5 - 7) * 4.0 + (j4 - 7) * 3.5 - (au - 15) * 2.5
                        d1_winners.append((m7s, est_save, j4, j5, p4c, au, r5i))
    # Keep best per (j4, j5, au)
    best_d1 = {}
    for row in d1_winners:
        key = (row[2], row[3], row[5])
        if key not in best_d1 or row[0] > best_d1[key][0]:
            best_d1[key] = row
    for key in sorted(best_d1.keys()):
        m7s, est_save, j4, j5, p4c, au, r5i = best_d1[key]
        print(f"  [49k PASS] D1(j4={j4},j5={j5:2d},p4={p4c:3s},au={au},r5={r5i:4s}) est_save={est_save:+5.1f}T | 49k_L7={m7s/1e6:+7.2f}M", flush=True)

    print(f"\n=== 2. DIV2 DELAYED u[-1] ALLOCATION SCREEN (49k -> EXACT 3.13M!) ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    d2_winners = []
    for au in (15, 17):
        s1, _, _ = div1_m7_param(q_s.astype(np.int64), dr_s.astype(np.int64), adapt_upto=au)
        D_s = imodel.div2_dividend(s1, np.zeros(len(idx_s), dtype=np.int64)) ^ code_arr[np.maximum(0, k_s.astype(np.int64) - 7)]
        for jm1 in (13, 14, 15, 16, 17, 18, 19):
            for p0c in ("dm1", "mux", "z", "1-z"):
                for ui in ("zero", "one", "orig"):
                    _, P_s, w2 = div2_delayed(q_s.astype(np.int64), D_s, jm1=jm1, p0_cin=p0c, mux_upto=18, um1_init=ui)
                    if w2 > 0: continue
                    m7s, _, _ = eval_curve_sub(k_s, q_s, P_s, 7, h7, ref_s, tol_s, d_warm, b_warm)
                    if m7s > 2e7:
                        est_save = (jm1 - 12) * 3.5 - (au - 15) * 2.5
                        d2_winners.append((m7s, est_save, au, jm1, p0c, ui))
    best_d2 = {}
    for row in d2_winners:
        key = (row[2], row[3])
        if key not in best_d2 or row[0] > best_d2[key][0]:
            best_d2[key] = row
    for key in sorted(best_d2.keys()):
        m7s, est_save, au, jm1, p0c, ui = best_d2[key]
        print(f"  [49k PASS] D2(au={au},jm1={jm1:2d},p0={p0c:3s},ui={ui:4s}) est_save={est_save:+5.1f}T | 49k_L7={m7s/1e6:+7.2f}M", flush=True)

    # === 3. EXACT ALL-3,133,452-INPUT + PHYSICAL CNOT TAPS ON BEST DELAYED CANDIDATES! ===
    print(f"\n=== 3. EXACT ALL-3.13M + PHYSICAL CNOT TAPS ON TOP DELAYED CANDIDATES ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    # Test highest-saving DIV1 winners on ALL 3.13M!
    top_d1 = sorted(best_d1.values(), key=lambda z: (-z[1], -z[0]))[:10]
    for m7s, est_save, j4, j5, p4c, au, r5i in top_d1:
        P_arr = np.empty(N_FULL, dtype=np.int32)
        wr_all = 0
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            s1, _, w1 = div1_delayed(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), j5=j5, j4=j4, p4_cin=p4c, adapt_upto=au, r5_init=r5i)
            if w1 > 0: wr_all = w1; break
            D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
            _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
            if w2 > 0: wr_all = w2; break
            P_arr[lo:hi] = P_c
        if wr_all > 0:
            print(f"  [WRAP!] D1(j4={j4},j5={j5},p4={p4c},au={au},r5={r5i}) wraps={wr_all}", flush=True)
            continue
        greedy_taps_fast(f"D1(j4={j4},j5={j5:2d},{p4c},au={au},{r5i}) L7", k_all, q_all, P_arr, 7, h7, ref_arr, tol_arr, d_warm, b_warm, rounds=3)

    # Test highest-saving DIV2 winners on ALL 3.13M!
    top_d2 = sorted(best_d2.values(), key=lambda z: (-z[1], -z[0]))[:8]
    for m7s, est_save, au, jm1, p0c, ui in top_d2:
        P_arr = np.empty(N_FULL, dtype=np.int32)
        wr_all = 0
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            s1, _, w1 = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
            _, P_c, w2 = div2_delayed(q_all[lo:hi].astype(np.int64), D_c, jm1=jm1, p0_cin=p0c, mux_upto=18, um1_init=ui)
            if w2 > 0: wr_all = w2; break
            P_arr[lo:hi] = P_c
        if wr_all > 0:
            print(f"  [WRAP!] D2(au={au},jm1={jm1},p0={p0c},ui={ui}) wraps={wr_all}", flush=True)
            continue
        greedy_taps_fast(f"D2(au={au},jm1={jm1:2d},{p0c},{ui}) L7", k_all, q_all, P_arr, 7, h7, ref_arr, tol_arr, d_warm, b_warm, rounds=3)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
