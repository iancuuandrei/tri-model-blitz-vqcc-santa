# SPDX-License-Identifier: Apache-2.0
"""Phase 1 v2: Fast, Properly-Centered Exhaustive 3,133,452-Input Screen for:
  0. Ideal U_exact step={2, 4, 8} ceiling on m=6 (RAW0, RAW1, REL33, x>=1 & x>=4)
  1. m=6 DIV1_lin with P_20 (step 2), P_19 (step 4), P_18 (step 8) — properly centered!
  2. m=6 j6_1 Continued-Root with P_20, P_19, P_18 — properly centered!
  3. m=5 Quick Precision & Budget Check (DIV1_lin & CR alpha=1)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_screen import eval_relaxed_m6, solve_lp_m6, check_o35_end_invariants, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param
from phase1_coarse_screen import div2_m6_rows, screen_m5_quick


def h_taylor_centered_m6(step_bits, L_eff, mode="lin", u_bias=0.0):
    """Exact midpoint Taylor H_step(T) in units of `2^step_bits`, properly centered so:
      `step * H_tab + u_bias` best approximates `U_ho(p_mid)`!
    Returns H_tab (int64).
    """
    step = 1 << step_bits
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    t = np.arange(-hn, hn, dtype=np.int64)
    # P_mid = (t + 0.5) * 2^L_eff (in P_bits units).
    # Actual P_20 = P_bits_val * 2^(step_bits - 1) + low_bits (mean = 0.5 * (2^(step_bits - 1) - 1)).
    # In U units, 2*P_20 = step * P_bits_val + 2 * low_bits, where 2*low_bits has mean = step/2 - 1!
    # Wait: p_mid for P_20 = (t + 0.5) * 2^(L_eff + step_bits - 1) ALREADY includes the mean of low_bits!
    pf = (t.astype(np.float64) + 0.5) * (2.0 ** (L_eff + step_bits - 27))
    if mode == "lin":
        u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
    else:
        u_ho = (pf * pf / (1.0 - pf)) * (2.0 ** 27)
    return np.rint((u_ho + u_bias) / float(step)).astype(np.int64)


def eval_probe(q, k, u0, u1, ref_arr, tol, p_idx):
    y0, _ = E.main_m(q[p_idx], u0[p_idx], 6)
    w0 = T_mod.obs_standard(y0, k[p_idx])
    y1, _ = E.main_m(q[p_idx], u1[p_idx], 6)
    w1 = T_mod.obs_standard(y1, k[p_idx])
    mr0, cr0, mrel, crel, wx = eval_relaxed_m6(w0, w1, ref_arr[p_idx], tol[p_idx], n_rot=33)
    mr1, cr1, _, _, _ = solve_lp_m6(w1, ref_arr[p_idx], tol[p_idx], n_rot=33, bias_zero=True)
    return mr0, mr1, mrel, crel, wx


def eval_full_3m(q, k, u0, u1, ref_arr, tol):
    w0 = np.empty(MAX_X, np.int64)
    w1 = np.empty(MAX_X, np.int64)
    for lo in range(0, MAX_X, 262144):
        sl = slice(lo, min(MAX_X, lo + 262144))
        y0, _ = E.main_m(q[sl], u0[sl], 6)
        w0[sl] = T_mod.obs_standard(y0, k[sl])
        y1, _ = E.main_m(q[sl], u1[sl], 6)
        w1[sl] = T_mod.obs_standard(y1, k[sl])
    mr0, cr0, mrel, crel, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
    mr1, cr1, wx1, _, _ = solve_lp_m6(w1, ref_arr, tol, n_rot=33, bias_zero=True)
    return mr0, cr0, mr1, cr1, mrel, crel, wx


def screen_case(label, q, k, P_raw, step_bits, L_eff, mode, scale_mode, ref_arr, tol, p_idx, full_thresh=-15_000_000):
    step = 1 << step_bits
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    if scale_mode == "p_xor":
        P = P_raw ^ np.where(k <= 7, 0, k - 7)
        tag = np.zeros_like(k)
    elif scale_mode == "u_tag":
        P = P_raw
        tag = np.where(k <= 7, 0, np.where(k == 8, 1, 3))
    elif scale_mode == "u0_p0":
        P = P_raw ^ (k == 9).astype(np.int64)
        tag = (k >= 8).astype(np.int64)
    else:
        raise ValueError(scale_mode)

    T = P >> L_eff
    # Theoretical center: 2*P_20 = step*P_bits + (step/2 - 1) + noise,
    # and u0/u1 = step*(P_bits + H) + off + {0, 1} -> mean = step*(P_bits + H) + off + 0.5.
    # So we want step*H + off + 0.5 approx U_ho + (step/2 - 1)  =>  u_bias_ideal = (step/2 - 1.5) - off!
    off_list = [0] if step_bits == 1 else ([0, 2] if step_bits == 2 else [0, 2, 4, 6])
    best = None
    for off in off_list:
        ub0 = (step / 2.0 - 1.5) - off
        for du in (-1.5, -0.5, 0.0, +0.5, +1.5):
            H_tab = h_taylor_centered_m6(step_bits, L_eff, mode=mode, u_bias=ub0 + du)
            # Edge-cap ONLY overflowing top bins so max(u) <= 2^20 - 2 (no whole-table shift!)
            Hv = H_tab[T + hn]
            base = (P + Hv) << step_bits
            u0 = (base + off) ^ tag
            u1 = u0 ^ 1
            umax = int(np.maximum(u0, u1).max())
            if umax >= (1 << 20):
                # Cap the top bin(s) of H_tab by the exact excess!
                H_tab = H_tab.copy()
                bad_bins = np.unique(T[(u0 >= (1 << 20)) | (u1 >= (1 << 20))])
                for tb in bad_bins:
                    mask_b = T == tb
                    p_bmax = int(P[mask_b].max())
                    # Need (p_bmax + h_new)*step + off + 1 <= (1<<20) - 1 (and with tag<=3 -> <= (1<<20)-4)
                    h_cap = (((1 << 20) - 1 - off - 3) // step) - p_bmax
                    H_tab[tb + hn] = min(H_tab[tb + hn], h_cap)
                Hv = H_tab[T + hn]
                base = (P + Hv) << step_bits
                u0 = (base + off) ^ tag
                u1 = u0 ^ 1
            if int(np.minimum(u0, u1).min()) < -(1 << 20) or int(np.maximum(u0, u1).max()) >= (1 << 20):
                continue
            mr0, mr1, mrel, crel, wxp = eval_probe(q, k, u0, u1, ref_arr, tol, p_idx)
            if best is None or mrel > best[0]:
                best = (mrel, mr0, mr1, off, ub0 + du, H_tab, u0, u1, Hv, wxp)

    if best is None:
        print(f"  [OVF ] {label:46s}", flush=True)
        return None

    pm_rel, pm_r0, pm_r1, off, ub_used, H_tab, u0, u1, Hv, wxp = best
    C_v = ((P & ((1 << L_eff) - 1)) + Hv) >> L_eff
    if pm_rel < full_thresh:
        # Also check x >= 4 probe if x<=3 failed!
        note = ""
        if wxp <= 4:
            p4 = p_idx[p_idx >= 3]
            _, _, m4, _, _ = eval_probe(q, k, u0, u1, ref_arr, tol, p4)
            note = f" [x>=4:{m4/1e6:+.1f}M]"
        print(
            f"  [FAIL] {label:46s} off={off} ub={ub_used:+4.1f} H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] "
            f"C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | pR33={pm_rel/1e6:+6.1f}M pRAW={max(pm_r0,pm_r1)/1e6:+6.1f}M{note}",
            flush=True,
        )
        return dict(label=label, status="probe_fail", probe_rel=int(pm_rel), probe_raw=int(max(pm_r0, pm_r1)),
                    H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())])

    mr0, cr0, mr1, cr1, mrel, crel, wx = eval_full_3m(q, k, u0, u1, ref_arr, tol)
    inv_bad = check_o35_end_invariants(q, u0 & ~1) if mrel > 0 else {}
    status = "WIN!" if mrel > 0 else "FAIL"
    best_raw = max(mr0, mr1)
    best_raw_ch = cr0 if mr0 >= mr1 else cr1
    print(
        f"  [{status}] {label:46s} off={off} ub={ub_used:+4.1f} H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] "
        f"C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | "
        f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW={best_raw/1e6:+6.1f}M({best_raw_ch:6.2f}T) wx={wx} bad={inv_bad}",
        flush=True,
    )
    return dict(
        label=label, status=status, step_bits=step_bits, L_eff=L_eff, mode=mode, scale_mode=scale_mode,
        off=off, ub=ub_used, H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())],
        m33_rel=int(mrel), ch33_rel=round(crel, 4), m33_raw=int(best_raw), ch33_raw=round(best_raw_ch, 4),
        wx=int(wx), inv_bad=inv_bad,
    )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]
    tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, MAX_X, 37)])
    p4_idx = p_idx[p_idx >= 3]
    print(f"Loaded ALL {len(x):,} m=6 inputs in {time.time()-t0:.2f}s.", flush=True)

    # =========================================================================
    # TRACK 0: IDEAL U_exact QUANTIZATION CEILING ON m = 6 (step = 2, 4, 8)
    # =========================================================================
    print("\n================ TRACK 0: IDEAL U_exact CEILING ON m = 6 (step = 2, 4, 8) ================", flush=True)
    c0 = (2 * q + 1) << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)
    for step_bits in (1, 2, 3):
        step = 1 << step_bits
        # Optimal quantization to multiples of `step` (centered at +step/2 or +0.5):
        # For RAW: nearest multiple of `step` (quant error +/- step/2)
        u_q_raw = np.clip(np.rint(U_exact / step).astype(np.int64) * step, -(1 << 20) + step, (1 << 20) - step)
        # For REL33 (u0 vs u0|1): nearest grid point `step*m + 0.5` (quant error +/- (step-1)/2!)
        u_q_rel = np.clip(np.rint((U_exact - 0.5) / step).astype(np.int64) * step, -(1 << 20) + step, (1 << 20) - step)
        mr0, mr1, mrel, crel, wxp = eval_probe(q, k, u_q_rel, u_q_rel | 1, ref_arr, tol, p_idx)
        mraw_p, craw_p, wxr, _, _ = solve_lp_m6(
            T_mod.obs_standard(E.main_m(q[p_idx], u_q_raw[p_idx], 6)[0], k[p_idx]),
            ref_arr[p_idx], tol[p_idx], n_rot=33, bias_zero=True
        )
        mr0_4, mr1_4, mrel_4, crel_4, _ = eval_probe(q, k, u_q_rel, u_q_rel | 1, ref_arr, tol, p4_idx)
        print(
            f"  IDEAL m=6 step={step} (U={21-step_bits}b+low): "
            f"pRAW={mraw_p/1e6:+6.1f}M({craw_p:6.2f}T,wx={wxr}) | "
            f"pR33={mrel/1e6:+6.1f}M({crel:6.2f}T,wx={wxp}) | "
            f"x>=4 pR33={mrel_4/1e6:+6.1f}M({crel_4:6.2f}T) pRAW={max(mr0_4,mr1_4)/1e6:+6.1f}M",
            flush=True,
        )

    all_res = []

    # =========================================================================
    # TRACK A: m = 6 DIV1_lin with P_20 (step 2), P_19 (step 4), P_18 (step 8)
    # =========================================================================
    print("\n================ TRACK A: m = 6 DIV1_lin (PROPERLY CENTERED) ================", flush=True)
    D_map = {}
    for nm, F1, mu, jp1 in [("F1=5_mux_s", 5, 19, "s"), ("F1=5_dm1_1ms", 5, 0, "1ms")]:
        _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=mu, jpre1_mode=jp1)
        assert not w1
        D_map[nm] = D

    lin_tests = [
        # P_20 baselines (check RAW vs REL33!):
        ("F1=5_mux_s",   "D2_r19_m19", 19, 1, 19, 1, 7, "p_xor"),
        ("F1=5_dm1_1ms", "D2_r19_m19", 19, 1, 19, 1, 7, "p_xor"),
        ("F1=5_dm1_1ms", "D2_r19_dm1", 19, 1, 0,  1, 6, "p_xor"),
        # P_19 (step 4, 18-row DIV2!):
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 6, "u_tag"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u_tag"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_dm1", 18, 1, 0,  2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_f20m",18, 0, 18, 2, 5, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_m18", 18, 1, 18, 2, 6, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        # P_18 (step 8, 17-row DIV2!):
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 5, "u_tag"),
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 4, "u_tag"),
        ("F1=5_dm1_1ms", "D2_r17_m17", 17, 1, 17, 3, 4, "u_tag"),
    ]
    P_cache = {}
    for d1_nm, d2_lbl, r2, F2, mu2, sb, Le, sm in lin_tests:
        key = (d1_nm, d2_lbl)
        if key not in P_cache:
            _, P_r, w2 = div2_m6_rows(q, D_map[d1_nm], rows=r2, F2=F2, mux_upto=mu2)
            assert not w2
            P_cache[key] = P_r
        lbl = f"LIN {d1_nm}+{d2_lbl} P{21-sb} L={Le} {sm}"
        r = screen_case(lbl, q, k, P_cache[key], sb, Le, "lin", sm, ref_arr, tol, p_idx)
        if r:
            all_res.append(r)

    # =========================================================================
    # TRACK B: m = 6 j6_1 CONTINUED-ROOT (PROPERLY CENTERED)
    # =========================================================================
    print("\n================ TRACK B: m = 6 j6_1 CONTINUED-ROOT (PROPERLY CENTERED) ================", flush=True)
    db_j61 = np.load(CURVE / "p_j6_1.npy")
    P20_j61_raw = db_j61["p"].astype(np.int64) ^ np.where(k <= 7, 0, k - 7)
    P19_j61_raw = P20_j61_raw >> 1
    P18_j61_raw = P20_j61_raw >> 2

    cr_tests = [
        ("j61_P20 L=6 p_xor", P20_j61_raw, 1, 6, "p_xor"),
        ("j61_P20 L=7 p_xor", P20_j61_raw, 1, 7, "p_xor"),
        ("j61_P20 L=8 p_xor", P20_j61_raw, 1, 8, "p_xor"),
        # P_19 (step 4):
        ("j61_P19 L=5 u_tag", P19_j61_raw, 2, 5, "u_tag"),
        ("j61_P19 L=5 u0_p0", P19_j61_raw, 2, 5, "u0_p0"),
        ("j61_P19 L=6 u_tag", P19_j61_raw, 2, 6, "u_tag"),
        ("j61_P19 L=6 u0_p0", P19_j61_raw, 2, 6, "u0_p0"),
        ("j61_P19 L=7 u0_p0", P19_j61_raw, 2, 7, "u0_p0"),
        # P_18 (step 8):
        ("j61_P18 L=4 u_tag", P18_j61_raw, 3, 4, "u_tag"),
        ("j61_P18 L=5 u_tag", P18_j61_raw, 3, 5, "u_tag"),
    ]
    for lbl, Pr, sb, Le, sm in cr_tests:
        r = screen_case(lbl, q, k, Pr, sb, Le, "cr", sm, ref_arr, tol, p_idx)
        if r:
            all_res.append(r)

    # =========================================================================
    # TRACK C: QUICK m = 5 PRECISION & BUDGET CHECK
    # =========================================================================
    screen_m5_quick(ref_arr, tol)

    (HERE / "phase1_coarse_v2_results.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nPhase 1 v2 complete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
