# SPDX-License-Identifier: Apache-2.0
"""Track (b) & (c) 100%-Unitary 18-bit D18 (rows=17) -> 19-bit P19 -> 20-bit U Full-3.13M Screen!

Tests ALL 100%-unitary (ZERO leftover wire!) combinations of:
  - DIV1 (17 rows -> 18-bit D18):
      * HYB K=5, F1=6 (cut='1ms'/'s', bias=0)
      * HYB K=4, F1=6 (cut='1ms'/'s', bias in {0,-1})
      * HYB K=5, F1=5 (cut='1ms'/'s', bias=0)
      * HYB K=4, F1=5 (cut='1ms'/'s', bias in {0,-1})
      * CR_a15, CR_a16 (skip baseline)
  - DIV2_18 (18 rows on 18-bit D18 + 1 sign copy = 19 wires -> 19-bit P19, ZERO leftover wire!):
      * F2 = 0: f0_s (~215 T, ZERO u[-1]!), f0_1ms (~215 T)
      * F2 = 1: dm1_s (~229 T, 0-T XOR u[-1] erase!), dm1_1ms (~229 T), m16_s (239 T), m17_s (241 T), mux_s (243 T)
  - FOLD_K:
      * Post-DIV2 FOLD_K on P19[0..1] (clean obs_lin)
      * Pre-DIV2 FOLD_K on D18[0..1] (check all 6 codes w/ obs_lin & skip_obs!)
  - Joint Track (b) BM_TAIL variants (`exact`, `j3=dm1`, `j6 low=1`, `j3=dm1 + j6 low=1`)
    AND true 32-rotation (`w & ~1`, drop_bit0=True) screen on top winners!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
U19_DIR = ARCH / "q35_q36_u19"
HYB_DIR = ARCH / "q36_hybrid_div1"
ROUTER_OPT = ARCH / "router_opt"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, U19_DIR, HYB_DIR, ROUTER_OPT, Q36BE, Q36LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from folded import correction
from exception import offset
from router_opt import observable_lin
from router import observable as skip_obs
from fast_models import load_or_build_cache, div2_18_fast
from exact_lp_3m import solve_lp_3m_exact
from probe_abc_exact import _div1_hyb_f6_inline
from probe_b_c_r160_and_gates import run_physical_r160, phase_charge, bm_tail_custom
import screen_phase1_3m as hyb_s


def div2_18_f0_fast(Q: np.ndarray, D18: np.ndarray, j10_mode: str = "s"):
    """100%-unitary 18-row DIV2 on 18-bit D18 with F2 = 0 (ZERO u[-1] wire, ~215 T!)."""
    d = 2 * Q + 1
    V = D18.astype(np.int64).copy()
    z = {1: (V < 0).astype(np.int64)}
    ovfs = []
    for j in range(1, 19):
        if j <= 9:
            T = d << (9 - j)
            cin = 0
        elif j == 10:
            T = d >> 1
            cin = (1 - z[10]) if j10_mode == "1ms" else z[10]
        else:
            # j = 11..18, p = 0, t = 9 - j, sh = j - 9, cin = d[j - 10]
            sh = j - 9
            T = d >> sh
            cin = (d >> (sh - 1)) & 1
        V = V - (1 - 2 * z[j]) * (T + cin)
        V, ov = hyb_s._check_wrap(V, 18 if j == 1 else 19 - j)
        if ov:
            ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P19 = -(z[1] << 18)
    for j in range(2, 20):
        P19 = P19 + ((1 - z[j]) << (19 - j))
    return P19, ovfs


def check_true_32rot(label, q, k, U_full, target, tol, off_u, j3_mode="mux", j6_low=0, fmask=3):
    """Exact 3.13M relaxed ceiling for TRUE 32-rotation (w & ~1, dropping angles[0]!)."""
    N = len(q)
    u_even = U_full & ~1
    w0 = np.empty(N, dtype=np.int64)
    w1 = np.empty(N, dtype=np.int64)
    bs = 524288
    for lo in range(0, N, bs):
        hi = min(lo + bs, N); sl = slice(lo, hi)
        y0 = bm_tail_custom(q[sl], u_even[sl], j3_mode=j3_mode, j6_low=j6_low)
        y1 = bm_tail_custom(q[sl], u_even[sl] | 1, j3_mode=j3_mode, j6_low=j6_low)
        # TRUE 32-rot: zero out bit 0 of observable BEFORE computing err & LP!
        w0[sl] = observable_lin(y0, k[sl], fmask=fmask) & ~1
        w1[sl] = observable_lin(y1, k[sl], fmask=fmask) & ~1
    e0 = ((w0.astype(np.uint64) << 28) + off_u - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_u - target).view(np.int64)
    med = int(np.median(e0))
    pick = np.abs(e1 - med) < np.abs(e0 - med)
    lut_b = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11)[None, :]) & 1)
    for _ in range(3):
        wb = np.where(pick, w1, w0)
        m_rel, wx_rel, d_vec, b_val, _, _ = solve_lp_3m_exact(wb, k, target, tol, off_units=off_u)
        L0, L1, L2 = lut_b @ d_vec[0:11], lut_b @ d_vec[11:22], lut_b @ d_vec[22:33]
        s0 = tol - np.abs(e0 + b_val + L0[w0 & 0x7FF] + L1[(w0 >> 11) & 0x7FF] + L2[(w0 >> 22) & 0x7FF])
        s1 = tol - np.abs(e1 + b_val + L0[w1 & 0x7FF] + L1[(w1 >> 11) & 0x7FF] + L2[(w1 >> 22) & 0x7FF])
        np1 = s1 > s0
        if np.array_equal(np1, pick):
            break
        pick = np1
    ph32 = phase_charge(m_rel, rotations=32) if m_rel > 0 else 999.0
    print(f"  [TRUE 32-rot] {label:48s} | REL32={m_rel:+12,d} ({ph32:6.2f} T, wx={wx_rel+1})", flush=True)
    return int(m_rel), round(ph32, 4)


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    m4 = x >= 4
    n_in = (8 * q_in + 4) ** 2 + dr_in
    U_ideal = (1 << 27) * (4.0 * (2 * q_in + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)
    k7 = x >= 256

    # Build ALL 100%-unitary 18-bit D18 frontends (rows = 17)!
    d18_bank = {}
    d18_bank["CR_a15_F5"] = C["D18_a15"]
    for K in (4, 5):
        for cm in ("1ms", "s"):
            for bu in ((0, -1) if K == 4 else (0,)):
                _, D5, ov5 = hyb_s.div1_hyb_exact_hw(q_in, dr_in, K=K, F1=5, cut_mode=cm, bias_uK=bu)
                if not ov5:
                    d18_bank[f"H{K}_F5_{cm}_b{bu}"] = D5
                _, D6, ov6 = _div1_hyb_f6_inline(q_in, dr_in, K=K, rows=17, cut_mode=cm, bias_uK=bu)
                if not ov6:
                    d18_bank[f"H{K}_F6_{cm}_b{bu}"] = D6

    print(f"Built {len(d18_bank)} 100%-unitary 18-bit D18 frontends in {time.time()-t0:.1f}s", flush=True)

    # 1. Screen ALL (D18 x DIV2_18) pairs by 3.13M spanU(k<=7) (post-DIV2 FOLD_K on P19)!
    cands = []
    for d1n, D18 in d18_bank.items():
        for d2_lbl, d2_kind, p_arg in [
            ("D2_f0_s (~215T)",    "f0", "s"),
            ("D2_f0_1ms (~215T)",  "f0", "1ms"),
            ("D2_dm1_s (~229T)",   "f1", ("dm1", "s")),
            ("D2_dm1_1ms (~229T)", "f1", ("dm1", "1ms")),
            ("D2_m16_s (239T)",    "f1", ("m16", "s")),
            ("D2_m17_s (241T)",    "f1", ("m17", "s")),
            ("D2_mux_s (243T)",    "f1", ("mux", "s")),
        ]:
            if d2_kind == "f0":
                P19, ov2 = div2_18_f0_fast(q_in, D18, j10_mode=p_arg)
                if ov2:
                    continue
            else:
                mode, j10 = p_arg
                _, P19 = div2_18_fast(q_in, D18, j10_mode=j10, mode=mode)
            P19_fold = P19 ^ cx
            U = 2 * P19_fold + h_skip[np.clip((P19_fold >> 7) + 2048, 0, 4095)]
            u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P19_fold) < 0)))
            if u_ovf:
                continue
            eU = U[k7] - U_ideal[k7]
            sp = float(eU.max() - eU.min())
            if sp < 16.5:
                cands.append((sp, d1n, d2_lbl, U, P19, float(eU.min()), float(eU.max())))

    cands.sort(key=lambda r: r[0])
    print(f"\n=== TOP 30 100%-UNITARY D18 (17-row) + DIV2_18 (18-row -> 19-bit P19) BY 3.13M spanU ===", flush=True)
    for sp, d1n, d2n, _, _, emn, emx in cands[:30]:
        print(f"  {d1n:16s} + {d2n:18s} | spanU(k<=7)={sp:5.2f} U [{emn:+6.2f}, {emx:+6.2f}]", flush=True)

    # 2. Pick top diverse winners across DIV1 (H5_F6, H5_F5, H4_F6, H4_F5) x DIV2 (f0, dm1, m16, m17, mux)
    #    and run EXACT 3.13M REL33 + physical r160 PHYS33 + Track (b) BM_TAIL + TRUE 32-rot!
    print("\n=== PHYSICAL r160 TAPS ON TOP 100%-UNITARY D18 + DIV2_18 WINNERS (x >= 4, obs_lin) ===", flush=True)
    by_key = {}
    for rec in cands:
        sp, d1n, d2n, U, P19, _, _ = rec
        d1g = d1n[:5]  # H5_F6, H5_F5, H4_F6, H4_F5, CR_a1
        d2g = d2n.split()[0]  # D2_f0_s, D2_dm1_s, ...
        if d2g.startswith("D2_f0"): d2g = "D2_f0"
        elif d2g.startswith("D2_dm1"): d2g = "D2_dm1"
        key = (d1g, d2g)
        if key not in by_key:
            by_key[key] = rec

    res = []
    # Priority shortlist to test thoroughly
    priority_keys = [
        ("H5_F6", "D2_mux_s"),
        ("H5_F6", "D2_m17_s"),
        ("H5_F6", "D2_m16_s"),
        ("H5_F6", "D2_dm1"),
        ("H5_F6", "D2_f0"),
        ("H5_F5", "D2_dm1"),
        ("H5_F5", "D2_m17_s"),
        ("H4_F6", "D2_dm1"),
        ("H4_F6", "D2_m17_s"),
        ("H4_F5", "D2_dm1"),
    ]
    for pk in priority_keys:
        if pk not in by_key:
            continue
        sp, d1n, d2n, U, _, _, _ = by_key[pk]
        r = run_physical_r160(f"{d1n} + {d2n} (post-D2 FOLD_K)", q_in[m4], k_route[m4], U[m4],
                              target[m4], tol[m4], off_u[m4], use_skip_obs=False, fmask=3, rounds=3)
        r["spanU"] = round(sp, 3)
        res.append(r)

    # 3. Also test PRE-DIV2 FOLD_K on D18[0..1] for H5_F6 + D2_dm1 / D2_mux (saves +7 T C6->C7 in DIV2!)
    print("\n=== PRE-DIV2 FOLD_K ON D18[0..1] CHECK (H5_F6_1ms_b0 + D2_dm1_s / D2_mux_s) ===", flush=True)
    if "H5_F6_1ms_b0" in d18_bank:
        D_h5 = d18_bank["H5_F6_1ms_b0"]
        for d2m, j10 in [("dm1", "s"), ("mux", "s")]:
            for use_skip in (False, True):
                _, P19_pre = div2_18_fast(q_in, D_h5 ^ cx, j10_mode=j10, mode=d2m)
                U_pre = 2 * P19_pre + h_skip[np.clip((P19_pre >> 7) + 2048, 0, 4095)]
                lbl = f"H5_F6 PRE-D2 FOLD_K + D2_{d2m} ({'skip_obs' if use_skip else 'obs_lin'})"
                r = run_physical_r160(lbl, q_in[m4], k_route[m4], U_pre[m4],
                                      target[m4], tol[m4], off_u[m4], use_skip_obs=use_skip, fmask=3, rounds=3)
                res.append(r)

    # 4. Joint Track (b) BM_TAIL (j3=dm1, j6 low=1, j3+j6) + TRUE 32-ROT on best H5_F6 unitary!
    print("\n=== JOINT TRACK (b) BM_TAIL + TRUE 32-ROT ON UNITARY H5_F6 D18 ===", flush=True)
    for pk in [("H5_F6", "D2_mux_s"), ("H5_F6", "D2_dm1"), ("H5_F5", "D2_dm1")]:
        if pk not in by_key:
            continue
        sp, d1n, d2n, U, _, _, _ = by_key[pk]
        check_true_32rot(f"{d1n} + {d2n} (BM exact)", q_in[m4], k_route[m4], U[m4], target[m4], tol[m4], off_u[m4])
        for j3m, j6l, tag in [("dm1", 0, "j3=dm1 (-2.5T)"), ("mux", 1, "j6=low1 (-2.0T)"), ("dm1", 1, "j3+j6 (-4.5T)")]:
            r = run_physical_r160(f"{d1n} + {d2n} + BM {tag}", q_in[m4], k_route[m4], U[m4],
                                  target[m4], tol[m4], off_u[m4], j3_mode=j3m, j6_low=j6l,
                                  use_skip_obs=False, fmask=3, rounds=3)
            res.append(r)

    (HERE / "d18_unitary_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> d18_unitary_results.json", flush=True)


if __name__ == "__main__":
    main()
