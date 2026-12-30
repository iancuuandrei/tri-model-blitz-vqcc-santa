# SPDX-License-Identifier: Apache-2.0
"""Fast, exact full-3.13M Phase 1 sweep for m=8 and m=9:
- Tests both pre-DIV2 CODE=(0,1,2) on D (reporting x>=256 AND exact failing x in 4..255)
  and post-DIV2 CODE=(0,1,2) on P (all x>=4!).
- Tests F1 in {5, 4, 3}, F2 in {1 (mux/dm1), 0 (mux/dm1)}, L in {7, 8, 9}, depth_u, cubic, mux_stop.
- Tests BOTH 33 rotations AND 32 rotations (dropping bit 0!), raw AND relaxed (u ^ b).
"""
from __future__ import annotations

import sys
import time
import json
from pathlib import Path
from math import log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import (
    load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, MAX_X
)
from phase1_clean_sweep import observable_std


def solve_lp_exact(w, target, tol, n_rot=33, skip_low_x=4):
    """Exact full-3.13M cutting-plane LP with fast convergence."""
    sl = slice(skip_low_x - 1, None)
    w_s = w[sl]
    t_s = target[sl]
    tol_s = tol[sl]
    err_s = ((w_s.astype(np.uint64) << 28) - t_s).view(np.int64)

    bits = list(range(33 - n_rot, 33))
    d_dim = len(bits) + 1
    med_err = int(np.median(err_s))
    raw_slack = tol_s - np.abs(err_s - med_err)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, min(300, len(w_s))),
        np.argpartition(raw_slack, 500)[:500],
        rng.integers(0, len(w_s), 1500),
    ]))

    c_obj = np.zeros(d_dim + 1)
    c_obj[-1] = -1.0
    bounds = [(-1e13, 1e13)] * (d_dim + 1)

    def make_A(ii):
        ww = w_s[ii]
        cols = [((ww >> b) & 1).astype(np.float64) for b in bits]
        cols.append(np.ones(len(ii), dtype=np.float64))
        return np.column_stack(cols)

    min_slack = -10**18
    min_i = -1
    d_best = None
    for _ in range(15):
        A_sub = make_A(idx)
        e_sub = err_s[idx].astype(np.float64)
        tl_sub = tol_s[idx].astype(np.float64)
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([tl_sub - e_sub, tl_sub + e_sub])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return -10**18, 999.0, -1, None
        sol = res.x
        lp_M = float(sol[-1])
        if lp_M < -5e6:
            return int(lp_M), 999.0, -1, None
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        pred = np.full(len(w_s), bias_int, dtype=np.int64)
        for k_b, b in enumerate(bits):
            pred += ((w_s >> b) & 1).astype(np.int64) * d_int[k_b]
        slack = tol_s - np.abs(err_s + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        d_best = (d_int, bias_int)
        if lp_M - min_slack < 2000.0:
            break
        worst_idx = np.argpartition(slack, 150)[:150]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + skip_low_x, d_best
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3)
    return min_slack, charge, min_i + skip_low_x, d_best


def relaxed_best_w(y0, y1, k, target, tol, d_hint=None):
    """For each x, choose u or u^1 (y0 or y1) maximizing slack under current bias/delta."""
    w0 = observable_std(y0, k)
    w1 = observable_std(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - target).view(np.int64)
    if d_hint is not None:
        d_int, bias_int = d_hint
        bits = list(range(33 - len(d_int), 33))
        p0 = np.full(len(w0), bias_int, dtype=np.int64)
        p1 = np.full(len(w1), bias_int, dtype=np.int64)
        for kb, b in enumerate(bits):
            p0 += ((w0 >> b) & 1).astype(np.int64) * d_int[kb]
            p1 += ((w1 >> b) & 1).astype(np.int64) * d_int[kb]
        pick1 = np.abs(e1 + p1) < np.abs(e0 + p0)
    else:
        med = int(np.median(e0[3:]))
        pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    return np.where(pick1, w1, w0), int(np.sum(pick1[3:]))


def run_eval(label, q, k, P, m, L, depth_u, shift, cub, ms, target, tol, skip_low_x=4):
    P_bits = 26 - m
    B = P_bits - L
    h = h_spec_m(m, L, depth_u, shift=shift, cubic_mode=cub)
    T = P >> L
    hv = h[T + (1 << (B - 1))]
    u = 2 * P + hv
    u_lim = 1 << P_bits
    u_ok = (u[3:].min() >= -u_lim) and (u[3:].max() < u_lim)
    sgn_bad = int(np.sum((u[3:] ^ P[3:]) < 0))
    P_low = P & ((1 << L) - 1)
    h_P = hv >> 1
    C_val = (P_low + h_P) >> L
    y0, _, w_bm = main_m(q, u, m, mux_stop=ms)
    y_bad = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
    w0 = observable_std(y0, k)
    m33, ch33, wx33, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=skip_low_x)
    m32, ch32, wx32, _ = solve_lp_exact(w0, target, tol, n_rot=32, skip_low_x=skip_low_x) if m33 > 0 else (-1, 999.0, -1, None)

    # Relaxed (u ^ b): do 2 alternating iterations of best-pick + LP!
    y1, _, _ = main_m(q, u ^ 1, m, mux_stop=ms)
    wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
    m33r, ch33r, wx33r, d33r = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=skip_low_x)
    if d33r is not None:
        wb2, _ = relaxed_best_w(y0, y1, k, target, tol, d33r)
        m33r2, ch33r2, wx33r2, d33r2 = solve_lp_exact(wb2, target, tol, n_rot=33, skip_low_x=skip_low_x)
        if m33r2 > m33r:
            m33r, ch33r, wx33r, d33r, wb = m33r2, ch33r2, wx33r2, d33r2, wb2
    m32r, ch32r, wx32r, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=skip_low_x) if m33r > 0 else (-1, 999.0, -1, None)

    rec = dict(
        label=label, m=m, L=L, d=depth_u, sh=shift, cub=cub, ms=ms,
        hP=[int(h_P[3:].min()), int(h_P[3:].max())],
        C=[int(C_val[3:].min()), int(C_val[3:].max())],
        bad=[sgn_bad, w_bm, y_bad, int(not u_ok)],
        raw33=int(m33), ch33=round(ch33, 2),
        raw32=int(m32), ch32=round(ch32, 2),
        rel33=int(m33r), ch33r=round(ch33r, 2),
        rel32=int(m32r), ch32r=round(ch32r, 2),
    )
    print(
        f"  {label:32s} L={L} d={depth_u:2d} sh={shift:+d} {cub:4s} ms={ms} "
        f"hP={str(rec['hP']):10s} C={str(rec['C']):7s} bad={rec['bad']} | "
        f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) RAW32={m32/1e6:+6.1f}M({ch32:6.2f}T) | "
        f"REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
        flush=True,
    )
    return rec


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    k_code = np.where(k8 >= 7, code_arr[np.clip(k8 - 7, 0, 2)], 0)

    results = []
    print("=== m=8 SWEEP WITH POST-DIV2 CODE=(0,1,2) ON P (ALL x = 4..3,133,452!) ===", flush=True)
    frontends = [
        ("F1=5_au14 + F2=1_mux17", 5, 14, 1, 17),
        ("F1=5_au14 + F2=1_mux15", 5, 14, 1, 15),
        ("F1=5_au14 + F2=1_dm1",   5, 14, 1, 0),
        ("F1=5_au12 + F2=1_dm1",   5, 12, 1, 0),
        ("F1=5_au0  + F2=1_mux17", 5, 0,  1, 17),
        ("F1=5_au0  + F2=1_dm1",   5, 0,  1, 0),
        ("F1=5_au14 + F2=0_mux17", 5, 14, 0, 17),
        ("F1=5_au14 + F2=0_dm1",   5, 14, 0, 0),
        ("F1=4_au14 + F2=1_mux17", 4, 14, 1, 17),
        ("F1=4_au14 + F2=1_dm1",   4, 14, 1, 0),
        ("F1=4_au12 + F2=1_mux17", 4, 12, 1, 17),
        ("F1=4_au12 + F2=1_dm1",   4, 12, 1, 0),
        ("F1=4_au0  + F2=1_mux17", 4, 0,  1, 17),
        ("F1=4_au14 + F2=0_mux17", 4, 14, 0, 17),
        ("F1=3_au14 + F2=1_mux17", 3, 14, 1, 17),
    ]
    d1_c = {}
    P_clean = {}
    for f_name, F1, au, F2, mu in frontends:
        if (F1, au) not in d1_c:
            _, D, w1 = div1_fast(q8, dl8, 8, F1=F1, adapt_upto=au)
            d1_c[(F1, au)] = (D, w1)
        D, w1 = d1_c[(F1, au)]
        _, P, w2 = div2_fast(q8, D, 8, F2=F2, mux_upto=mu)
        assert w1 == 0 and w2 == 0
        P_clean[f_name] = P
        P_pc = P ^ k_code
        # Test primary L=8, d=11, sh=-2 (or -3), none, ms=3
        results.append(run_eval(f_name + " [P^c]", q8, k8, P_pc, 8, 8, 11, -2, "none", 3, target, tol, skip_low_x=4))

    print("\n=== m=8 FINE SWEEP ON TOP FRONTENDS (L=7/8/9, depth=10/11/12, shift, cubic, ms=2/3) ===", flush=True)
    for f_name in ("F1=5_au14 + F2=1_mux17", "F1=5_au14 + F2=1_dm1", "F1=4_au14 + F2=1_mux17", "F1=4_au14 + F2=1_dm1", "F1=5_au14 + F2=0_mux17"):
        P_pc = P_clean[f_name] ^ k_code
        for L, d_u, sh, cub, ms in [
            (8, 11, -3, "none", 3),
            (8, 11, -1, "none", 3),
            (8, 11, -2, "none", 2),
            (8, 11, -2, "1bit", 3),
            (8, 10, -2, "none", 3),
            (8, 12, -1, "none", 3),
            (7, 11, -2, "none", 3),
            (9, 11, -2, "none", 3),
        ]:
            results.append(run_eval(f_name + " [P^c]", q8, k8, P_pc, 8, L, d_u, sh, cub, ms, target, tol, skip_low_x=4))

    # Also test PRE-DIV2 CODE=(0,1,2) on D with x>=256 (to compare pre-DIV2 vs post-DIV2!)
    # AND check if CODE=(0,1,2) on D passes ALL x>=4 when x=4..15 uses extra<<11 OR when shift=-1!
    print("\n=== m=8 PRE-DIV2 CODE=(0,1,2) ON D (x>=4 vs x>=5) ===", flush=True)
    for f_name, F1, au, F2, mu in [
        ("F1=5_au14 + F2=1_mux17", 5, 14, 1, 17),
        ("F1=5_au14 + F2=1_dm1",   5, 14, 1, 0),
        ("F1=4_au14 + F2=1_mux17", 4, 14, 1, 17),
        ("F1=4_au14 + F2=1_dm1",   4, 14, 1, 0),
    ]:
        D, _ = d1_c[(F1, au)]
        D_c = D ^ k_code
        _, P_dc, _ = div2_fast(q8, D_c, 8, F2=F2, mux_upto=mu)
        results.append(run_eval(f_name + " [D^c x>=5]", q8, k8, P_dc, 8, 8, 11, -2, "none", 3, target, tol, skip_low_x=5))

    print("\n=== m=9 FULL 3.13M SWEEP WITH POST-DIV2 CODE=(0,1,2) ON P (ALL x>=4!) ===", flush=True)
    k9, n9, q9, dl9 = norm_root_m(x, 9)
    k_code9 = np.where(k9 >= 7, code_arr[np.clip(k9 - 7, 0, 2)], 0)
    for f_name, F1, au, F2, mu in [
        ("m9 F1=5_au13 + F2=1_mux16", 5, 13, 1, 16),
        ("m9 F1=5_au13 + F2=1_dm1",   5, 13, 1, 0),
        ("m9 F1=5_au13 + F2=0_mux16", 5, 13, 0, 16),
        ("m9 F1=5_au13 + F2=0_dm1",   5, 13, 0, 0),
        ("m9 F1=4_au13 + F2=1_mux16", 4, 13, 1, 16),
        ("m9 F1=4_au13 + F2=1_dm1",   4, 13, 1, 0),
        ("m9 F1=4_au0  + F2=1_dm1",   4, 0,  1, 0),
        ("m9 F1=4_au13 + F2=0_mux16", 4, 13, 0, 16),
        ("m9 F1=3_au13 + F2=1_dm1",   3, 13, 1, 0),
    ]:
        _, D9, w1 = div1_fast(q9, dl9, 9, F1=F1, adapt_upto=au)
        _, P9, w2 = div2_fast(q9, D9, 9, F2=F2, mux_upto=mu)
        assert w1 == 0 and w2 == 0
        P9_pc = P9 ^ k_code9
        for L, d_u, sh in [(7, 9, -2), (8, 9, -2)]:
            results.append(run_eval(f_name, q9, k9, P9_pc, 9, L, d_u, sh, "none", 3, target, tol, skip_low_x=4))

    (HERE / "phase1_v2_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nAll done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
