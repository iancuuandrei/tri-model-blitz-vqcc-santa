# SPDX-License-Identifier: Apache-2.0
"""15-second complete probe screen across ALL 3 tracks (Track A DIV1_lin, Track B j6_1 CR, Track C m=5)!
Computes exact 3.13M U_err span + 20k stratified LP margin (RAW and REL33) for EVERY variant!"""
from __future__ import annotations

import os, sys, time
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
from phase1_screen import eval_relaxed_m6, solve_lp_m6, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param
from phase1_coarse_screen import div2_m6_rows, screen_m5_quick
from phase1_coarse_v2 import h_taylor_centered_m6
from phase1_fast_all import build_u


def probe_only(label, q, k, P_raw, step_bits, L_eff, mode, scale_mode, ref_arr, tol, p_idx, U_exact):
    step = 1 << step_bits
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    if scale_mode == "p_xor":
        P = P_raw ^ np.where(k <= 7, 0, k - 7); tag = np.zeros_like(k)
    elif scale_mode == "u_tag":
        P = P_raw; tag = np.where(k <= 7, 0, np.where(k == 8, 1, 3))
    elif scale_mode == "u0_p0":
        P = P_raw ^ (k == 9).astype(np.int64); tag = (k >= 8).astype(np.int64)
    else:
        raise ValueError(scale_mode)

    T = P >> L_eff
    H0 = h_taylor_centered_m6(step_bits, L_eff, mode=mode, u_bias=0.0)
    bulk = k <= 7
    err0 = U_exact[bulk] - ((P[bulk] + H0[T[bulk] + hn]) << step_bits)
    mean_add = float(np.mean(err0))
    span_u = float(err0.max() - err0.min())

    off_list = [0] if step_bits == 1 else ([0, 2] if step_bits == 2 else [0, 2, 4, 6])
    best = None
    for off in off_list:
        ub_c = mean_add - off - 0.5
        for du in (-0.8, 0.0, +0.8):
            H_tab = h_taylor_centered_m6(step_bits, L_eff, mode=mode, u_bias=ub_c + du)
            H_tab, Hv, u0, u1 = build_u(P, T, H_tab, step_bits, off, tag, hn)
            if int(np.minimum(u0, u1).min()) < -(1 << 20) or int(np.maximum(u0, u1).max()) >= (1 << 20):
                continue
            y0, _ = E.main_m(q[p_idx], u0[p_idx], 6); w0p = T_mod.obs_standard(y0, k[p_idx])
            y1, _ = E.main_m(q[p_idx], u1[p_idx], 6); w1p = T_mod.obs_standard(y1, k[p_idx])
            mr0, _, mrel, crel, wxp = eval_relaxed_m6(w0p, w1p, ref_arr[p_idx], tol[p_idx], n_rot=33)
            if best is None or mrel > best[0]:
                best = (mrel, crel, mr0, off, ub_c + du, Hv, u0, u1, wxp)
    if best is None:
        print(f"  [OVF ] {label:44s}", flush=True)
        return
    mrel, crel, mr0, off, ub_u, Hv, u0, u1, wxp = best
    # Also check mr1 and x>=4
    y1, _ = E.main_m(q[p_idx], u1[p_idx], 6); w1p = T_mod.obs_standard(y1, k[p_idx])
    mr1, _, _, _, _ = solve_lp_m6(w1p, ref_arr[p_idx], tol[p_idx], n_rot=33, bias_zero=True)
    braw = max(mr0, mr1)
    C_v = ((P & ((1 << L_eff) - 1)) + Hv) >> L_eff
    tag_s = "WIN!" if mrel > 0 else "FAIL"
    print(
        f"  [{tag_s}] {label:44s} sp={span_u:4.1f} off={off} ub={ub_u:+4.1f} "
        f"H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | "
        f"pR33={mrel/1e6:+6.1f}M({crel:6.2f}T) pRAW={braw/1e6:+6.1f}M",
        flush=True,
    )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    c0 = (2 * q + 1) << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)
    p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, MAX_X, 197)])

    print("=== TRACK A: m = 6 DIV1_lin (P_20 / P_19 / P_18) ===", flush=True)
    D_map = {}
    for nm, F1, mu, jp1 in [("F1=5_mux_s", 5, 19, "s"), ("F1=5_dm1_s", 5, 0, "s"), ("F1=5_dm1_1ms", 5, 0, "1ms")]:
        _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=mu, jpre1_mode=jp1)
        assert not w1; D_map[nm] = D

    P_cache = {}
    for d1_nm, d2_lbl, r2, F2, mu2, sb, Le, sm in [
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u_tag"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 4, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        ("F1=5_dm1_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_dm1_s",   "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 5, "u_tag"),
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 4, "u_tag"),
    ]:
        key = (d1_nm, d2_lbl)
        if key not in P_cache:
            _, P_r, w2 = div2_m6_rows(q, D_map[d1_nm], rows=r2, F2=F2, mux_upto=mu2)
            assert not w2; P_cache[key] = P_r
        probe_only(f"LIN {d1_nm}+{d2_lbl} P{21-sb} L={Le} {sm}", q, k, P_cache[key], sb, Le, "lin", sm, ref_arr, tol, p_idx, U_exact)

    print("\n=== TRACK B: m = 6 j6_1 CONTINUED-ROOT (P_20 / P_19 / P_18) ===", flush=True)
    db_j61 = np.load(CURVE / "p_j6_1.npy")
    P20_j61_raw = db_j61["p"].astype(np.int64) ^ np.where(k <= 7, 0, k - 7)
    P19_j61_raw = P20_j61_raw >> 1
    P18_j61_raw = P20_j61_raw >> 2
    for lbl, Pr, sb, Le, sm in [
        ("j61_P20 L=6 p_xor", P20_j61_raw, 1, 6, "p_xor"),
        ("j61_P20 L=7 p_xor", P20_j61_raw, 1, 7, "p_xor"),
        ("j61_P20 L=8 p_xor", P20_j61_raw, 1, 8, "p_xor"),
        ("j61_P19 L=5 u_tag", P19_j61_raw, 2, 5, "u_tag"),
        ("j61_P19 L=5 u0_p0", P19_j61_raw, 2, 5, "u0_p0"),
        ("j61_P19 L=6 u_tag", P19_j61_raw, 2, 6, "u_tag"),
        ("j61_P19 L=6 u0_p0", P19_j61_raw, 2, 6, "u0_p0"),
        ("j61_P19 L=7 u0_p0", P19_j61_raw, 2, 7, "u0_p0"),
        ("j61_P18 L=4 u_tag", P18_j61_raw, 3, 4, "u_tag"),
        ("j61_P18 L=5 u_tag", P18_j61_raw, 3, 5, "u_tag"),
    ]:
        probe_only(lbl, q, k, Pr, sb, Le, "cr", sm, ref_arr, tol, p_idx, U_exact)

    # Track C: m = 5!
    screen_m5_quick(ref_arr, tol)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
