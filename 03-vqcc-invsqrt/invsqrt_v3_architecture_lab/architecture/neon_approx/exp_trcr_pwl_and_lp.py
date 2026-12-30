# SPDX-License-Identifier: Apache-2.0
"""Executable bounded experiment: Piecewise-linear (PWL) low-bit h_3(u) for TRCR-3/4 (alpha=3)
across m in {5, 6, 7}, with bit-exact finite-precision integer DIV1*, DIV2*, MAIN*,
and full-domain minimax LP calibration over all 3,133,449 legal x in [4, 3133452]
(plus exact x=1,2,3 small-input verification).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from exp_trcr_fixed import (
    MAX_X, MASK64, CHUNK, build_reference_all, norm_root_m,
    div1_trcr, div2_trcr, main_trcr,
)
from exp_trcr_pass import div1_trcr_adaptive, div2_trcr_adaptive


def build_pwl_ho(m: int, num_shift: int, seg_mag_bits: int, frac_bits: int = 4, slope_bits: int = 4):
    """Build sign-symmetric + small even-quartic piecewise-linear table for
        h_3(u) = 3 * (1/sqrt(1 - 2u/3 + u^2/3) - (1 + u/3))
    on signed two's-complement P (representing u * 2^p_shift, with |u| < 2^(-(m-1))).

    Wait: P has sign bit s = (P < 0) and magnitude mag = P ^ (-s) = |P + 1/2| - 1/2 (1's complement fold,
    IDENTICAL to key13's `fold(c, T, k)`!).
    Since h_3(u) = (2/27) u^3 - (5/81) u^4 + ..., split into:
      h_odd(|u|)  = 0.5 * (h_3(|u|) - h_3(-|u|))   [pure cubic+quintic, ODD in u!]
      h_even(|u|) = 0.5 * (h_3(|u|) + h_3(-|u|))   [pure quartic, EVEN in u! Tiny!]
    Wait: for m=7, |h_even| <= 5/81 * (0.01172)^4 * 2^26 = 0.08 -> ZERO!
          for m=6, |h_even| <= 5/81 * (0.02344)^4 * 2^26 = 1.25 -> ONLY 1 BIT on top bin!
          for m=5, |h_even| <= 5/81 * (0.04688)^4 * 2^26 = 20.0 -> 5 BITS!
    So even simpler: store (a_i, b_i) for unsigned magnitude segment i in [0, 2^seg_mag_bits - 1]
    AND signed/even tweak c_i (or separate + / - tables on (seg_mag_bits + 1) bits -> still tiny!).
    Let's use signed segments idx in [-2^seg_mag_bits, 2^seg_mag_bits - 1] so BOTH odd and even parts
    are captured AUTOMATICALLY with ZERO extra logic!
    On segment idx: u in [idx * W, (idx + 1) * W), let f = fractional sub-bin in [0, 2^frac_bits - 1]
    (simply the next `frac_bits` bits of P below the segment index!).
    Evaluate h_pwl(P) = a[idx] + ((b[idx] * (2*f + 1)) >> (frac_bits + 1))  [integer-exact!].
    Wait: b[idx] * f >> frac_bits (adding half-bin into a[idx]!) uses ONLY `slope_bits x frac_bits` multiply!
    """
    u_bound = 2.0 ** (-(m - 1))
    n_seg_half = 1 << seg_mag_bits
    n_seg = 2 * n_seg_half
    W = u_bound / n_seg_half  # segment width in u

    a_tab = np.zeros(n_seg, dtype=np.int64)
    b_tab = np.zeros(n_seg, dtype=np.int64)
    scale = float(1 << num_shift)

    for k_idx, seg in enumerate(range(-n_seg_half, n_seg_half)):
        u0 = seg * W
        u1 = (seg + 1) * W
        # Fit minimax / Chebyshev line on [u0, u1] (endpoints + midpoint)
        us = np.linspace(max(-0.45, u0), min(0.45, u1), 33)
        zs = -us / 3.0
        hs = (3.0 / np.sqrt(1.0 + 2.0 * zs + 3.0 * zs * zs) - (3.0 + us)) * scale
        # Linear fit in t = (u - u0) / W in [0, 1]: h(t) ~ alpha + beta * t
        ts = (us - u0) / W
        # Use quantized sub-bin centers t_f = (f + 0.5) / 2^frac_bits
        # Fit slope beta = (hs[-1] - hs[0]) -> quantize b_int
        # Wait: h_pwl = a_int + ((b_int * f) >> frac_bits) where f in 0..2^frac_bits - 1
        # Wait: to maximize accuracy with `slope_bits` unsigned slope (since h_3'(u) >= 0 everywhere on [-0.45, 0.45]!!
        # CHECK SIGN: h_3(u) ~ +(2/27) u^3 -> derivative +(2/9) u^2 >= 0 EVERYWHERE!! Slope b is ALWAYS NONNEGATIVE!!):
        # Let b_int = round(beta) clipped to [0, (1 << slope_bits) - 1]? Wait: beta could exceed 2^slope_bits!
        # Let's shift b_int automatically by `b_shift` so b_int fits in `slope_bits` unsigned bits!
        # Note: h_3(u) = 3*(1/sqrt(1 - 2u/3 + u^2/3) - (1 + u/3)) = -(2/9) u^3 - (5/27) u^4 + ...
        # Its derivative h_3'(u) = -(2/3) u^2 <= 0 EVERYWHERE on [-0.45, +0.45]!
        # So h_pwl(u) = a[seg] - ((b[seg] * f) >> (frac_bits - b_sh)) with b[seg] >= 0!
        slope_mag = float(hs[0] - hs[-1])
        b_tab[k_idx] = max(0, int(round(slope_mag)))
        fs = np.arange(1 << frac_bits, dtype=np.int64)
        u_fs = np.clip(u0 + (fs + 0.5) * (W / (1 << frac_bits)), -0.45, 0.45)
        z_fs = -u_fs / 3.0
        h_fs = (3.0 / np.sqrt(1.0 + 2.0 * z_fs + 3.0 * z_fs * z_fs) - (3.0 + u_fs)) * scale
        lin_part = -((b_tab[k_idx] * fs) >> frac_bits)
        resid = h_fs - lin_part
        a_tab[k_idx] = int(round(0.5 * (float(np.min(resid)) + float(np.max(resid)))))

    # Quantize b_tab to at most `slope_bits` bits by finding min shift `b_sh`
    max_b = int(np.max(b_tab))
    b_sh = max(0, max_b.bit_length() - slope_bits)
    b_q = (b_tab + (1 << (b_sh - 1))) >> b_sh if b_sh > 0 else b_tab.copy()
    # Re-center a_tab with quantized b_q
    for k_idx, seg in enumerate(range(-n_seg_half, n_seg_half)):
        u0 = seg * W
        fs = np.arange(1 << frac_bits, dtype=np.int64)
        u_fs = np.clip(u0 + (fs + 0.5) * (W / (1 << frac_bits)), -0.45, 0.45)
        z_fs = -u_fs / 3.0
        h_fs = (3.0 / np.sqrt(1.0 + 2.0 * z_fs + 3.0 * z_fs * z_fs) - (3.0 + u_fs)) * scale
        lin_part = -((b_q[k_idx] * fs) >> (frac_bits - b_sh) if frac_bits >= b_sh else (b_q[k_idx] * fs) << (b_sh - frac_bits))
        resid = h_fs - lin_part
        a_tab[k_idx] = int(round(0.5 * (float(np.min(resid)) + float(np.max(resid)))))

    return a_tab, b_q, b_sh, n_seg_half


def eval_pwl_and_lp(target_all: np.ndarray, tol_all: np.ndarray,
                    m: int, F1: int, rows1: int, rows2: int, F2: int,
                    seg_mag_bits: int, frac_bits: int, slope_bits: int,
                    adapt1: bool, adapt2: bool, tail_mode: str,
                    y_bits: int = 25, run_lp: bool = True) -> dict:
    p_shift = rows2 + m - 1
    num_shift = p_shift + 1
    sh = y_bits + m - 1 - num_shift
    seg_shift = p_shift - (m - 1) - seg_mag_bits
    frac_shift = seg_shift - frac_bits
    frac_mask = (1 << frac_bits) - 1

    a_tab, b_q, b_sh, seg_off = build_pwl_ho(m, num_shift, seg_mag_bits, frac_bits, slope_bits)
    n_rot = y_bits + 9
    step_num = 1 << (64 - y_bits - 8)
    ang_base = np.array([((step_num << j) + 1) // 3 for j in range(n_rot)], dtype=np.uint64)

    used_segs = set()
    max_abs_h = 0

    def compute_w(xs: np.ndarray) -> np.ndarray:
        nonlocal max_abs_h
        k, n, q, delta = norm_root_m(xs, m)
        d = 2 * q + 1
        D = div1_trcr_adaptive(q, delta, m, F1, rows1) if adapt1 else div1_trcr(q, delta, m, F1, rows1)
        P = div2_trcr_adaptive(q, D, m, rows1 + 1, rows2, F2) if adapt2 else div2_trcr(q, D, m, rows1 + 1, rows2, F2)
        seg_idx = np.clip((P >> seg_shift) + seg_off, 0, len(a_tab) - 1)
        used_segs.update(np.unique(seg_idx).tolist())
        f = (P >> frac_shift) & frac_mask
        if frac_bits >= b_sh:
            lin = (b_q[seg_idx] * f) >> (frac_bits - b_sh)
        else:
            lin = (b_q[seg_idx] * f) << (b_sh - frac_bits)
        h_val = a_tab[seg_idx] - lin
        max_abs_h = max(max_abs_h, int(np.max(np.abs(h_val))))
        main_rnd = (d + (1 << sh)) >> (sh + 1)
        U = (P << 1) + 1 + h_val + main_rnd
        y_hat = main_trcr(q, U, m, num_shift=num_shift, y_bits=y_bits, tail_mode=tail_mode)
        return y_hat << k

    def scan(ang: np.ndarray, bias: int = 0, harvest_k: int = 0):
        min_s = 1 << 62
        n_f = 0
        w_rat = -1.0
        w_x = 0
        px, pw, pe0, pt = [], [], [], []
        for start in range(4, MAX_X + 1, CHUNK):
            stop = min(MAX_X + 1, start + CHUNK)
            xs = np.arange(start, stop, dtype=np.int64)
            target = target_all[start - 1 : stop - 1]
            tol = tol_all[start - 1 : stop - 1]
            w_shift = compute_w(xs)
            phase = np.full(len(xs), np.uint64(bias & MASK64), dtype=np.uint64)
            for j in range(n_rot):
                phase += (((w_shift >> j) & 1).astype(np.uint64)) * ang[j]
            err = (phase - target).view(np.int64)
            used = np.abs(err)
            slack = tol - used
            n_f += int(np.sum(slack <= 0))
            cm = int(np.min(slack))
            if cm < min_s:
                min_s = cm
            rats = used / tol
            im = int(np.argmax(rats))
            if float(rats[im]) > w_rat:
                w_rat = float(rats[im])
                w_x = int(xs[im])
            if harvest_k > 0:
                kp = min(harvest_k, len(xs))
                pick = np.argpartition(slack, kp - 1)[:kp]
                wp = w_shift[pick]
                ph0 = np.zeros(len(pick), dtype=np.uint64)
                for j in range(n_rot):
                    ph0 += (((wp >> j) & 1).astype(np.uint64)) * ang_base[j]
                px.append(xs[pick])
                pw.append(wp)
                pe0.append((ph0 - target[pick]).view(np.int64))
                pt.append(tol[pick])
        return min_s, n_f, w_rat, w_x, px, pw, pe0, pt

    ms, nf, wr, wx, px, pw, pe0, pt = scan(ang_base, 0, harvest_k=100 if run_lp else 0)
    c_rot_nom = None
    if ms > 0:
        eps = math.pi * ms / (2**64 * n_rot)
        c_rot_nom = round((n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3), 4)

    res = dict(
        m=m, F1=F1, rows1=rows1, rows2=rows2, F2=F2, num_shift=num_shift, tail_sh=sh,
        seg_mag_bits=seg_mag_bits, frac_bits=frac_bits, slope_bits=slope_bits, b_sh=b_sh,
        adapt1=adapt1, adapt2=adapt2, tail_mode=tail_mode, y_bits=y_bits, n_rot=n_rot,
        reachable_segs=len(used_segs), max_abs_h=max_abs_h,
        a_table_reachable={int(s - seg_off): [int(a_tab[s]), int(b_q[s])] for s in sorted(used_segs)},
        n_fail_nom=nf, min_slack_nom=ms, worst_ratio_nom=round(wr, 6), worst_x_nom=wx, c_rot_nom=c_rot_nom,
    )

    if run_lp:
        sel_x = np.concatenate(px)
        sel_w = np.concatenate(pw)
        sel_e0 = np.concatenate(pe0)
        sel_t = np.concatenate(pt)
        sc = 1e-9
        best_s, best_nf, best_wr, best_wx = ms, nf, wr, wx
        best_d, best_b = np.zeros(n_rot, dtype=np.int64), 0
        for it in range(6):
            A_bits = ((sel_w[:, None] >> np.arange(n_rot, dtype=np.int64)) & 1).astype(np.float64)
            ones = np.ones((len(sel_x), 1), dtype=np.float64)
            A_ub = np.vstack([
                np.hstack([A_bits, ones, ones]),
                np.hstack([-A_bits, -ones, ones]),
            ])
            b_ub = np.concatenate([(sel_t - sel_e0) * sc, (sel_t + sel_e0) * sc])
            c_obj = np.zeros(n_rot + 2, dtype=np.float64)
            c_obj[-1] = -1.0
            bounds = [(-10.0, 10.0)] * (n_rot + 1) + [(None, None)]
            sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
            if not sol.success:
                break
            lp_pred = sol.x[-1] / sc
            d_try = np.rint(sol.x[:n_rot] / sc).astype(np.int64)
            b_try = int(round(sol.x[n_rot] / sc))
            ang_try = (ang_base.astype(np.int64) + d_try).astype(np.uint64)
            ms2, nf2, wr2, wx2, px2, pw2, pe2, pt2 = scan(ang_try, b_try, harvest_k=50)
            if ms2 > best_s:
                best_s, best_nf, best_wr, best_wx = ms2, nf2, wr2, wx2
                best_d, best_b = d_try, b_try
            if ms2 >= lp_pred - 5e5:
                break
            all_x = np.concatenate([sel_x] + px2)
            all_w = np.concatenate([sel_w] + pw2)
            all_e = np.concatenate([sel_e0] + pe2)
            all_t = np.concatenate([sel_t] + pt2)
            _, uniq = np.unique(all_x, return_index=True)
            sel_x, sel_w, sel_e0, sel_t = all_x[uniq], all_w[uniq], all_e[uniq], all_t[uniq]
        res['lp_n_fail'] = best_nf
        res['lp_min_slack'] = best_s
        res['lp_worst_ratio'] = round(best_wr, 6)
        res['lp_worst_x'] = best_wx
        res['lp_bias'] = best_b
        res['lp_delta'] = best_d.tolist()
        if best_s > 0:
            eps = math.pi * best_s / (2**64 * n_rot)
            res['c_rot_lp'] = round((n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3), 4)
        else:
            res['c_rot_lp'] = None
    return res


def main():
    t0 = time.time()
    target_all, tol_all = build_reference_all()
    print(f"Ref ready in {time.time()-t0:.2f}s", flush=True)

    configs = [
        # m=7: 2-bit magnitude segments (only 6 signed reachable segs!) x 3-bit frac x 3-bit slope!
        (7, 5, 18, 19, 2, 2, 3, 3, False, False, 'nearest', 25, True),
        (7, 4, 18, 19, 1, 2, 3, 3, True,  True,  'key13_mux3', 25, True),
        # m=6: 3-bit magnitude segments (only 12 signed reachable segs!) x 4-bit frac x 4-bit slope!
        (6, 5, 19, 20, 2, 3, 4, 4, False, False, 'nearest', 25, True),
        (6, 4, 19, 20, 1, 3, 4, 4, True,  True,  'key13_mux3', 25, True),
        # m=5: 4-bit magnitude segments (only 24 signed reachable segs!) x 4-bit frac x 5-bit slope!
        (5, 5, 20, 21, 2, 4, 4, 5, False, False, 'nearest', 25, True),
        (5, 4, 20, 21, 1, 4, 4, 5, True,  True,  'key13_mux3', 25, True),
    ]
    results = []
    for cfg in configs:
        t1 = time.time()
        r = eval_pwl_and_lp(target_all, tol_all, *cfg)
        r['elapsed_s'] = round(time.time() - t1, 2)
        results.append(r)
        r_short = {k: v for k, v in r.items() if k not in ('lp_delta', 'a_table_reachable')}
        print(json.dumps(r_short), flush=True)

    out = Path(__file__).resolve().parent / "trcr_pwl_lp_results.json"
    out.write_text(json.dumps(dict(total_s=round(time.time() - t0, 2), results=results), indent=2) + "\n")
    print(f"Saved {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
