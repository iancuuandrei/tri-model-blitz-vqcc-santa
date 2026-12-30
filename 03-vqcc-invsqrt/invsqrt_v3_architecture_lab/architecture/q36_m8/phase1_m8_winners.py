# SPDX-License-Identifier: Apache-2.0
"""Laser-focused, super-fast full-3.13M sweep for m=8 and m=9 with valid C in {0,1} and zero overflow!"""
from __future__ import annotations

import sys, time, json
from pathlib import Path
from math import log2, pi
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, MAX_X
from phase1_clean_sweep import observable_std
from phase1_m8_sweep_v2 import solve_lp_exact, relaxed_best_w


def test_one(label, q, k, P, m, L, depth_u, shift, cub, ms, target, tol, skip_low_x=4):
    P_bits = 26 - m
    B = P_bits - L
    h = h_spec_m(m, L, depth_u, shift=shift, cubic_mode=cub)
    T = P >> L
    hv = h[T + (1 << (B - 1))]
    u = 2 * P + hv
    u_lim = 1 << P_bits
    u_ok = (u[skip_low_x - 1 :].min() >= -u_lim) and (u[skip_low_x - 1 :].max() < u_lim)
    sgn_bad = int(np.sum((u[skip_low_x - 1 :] ^ P[skip_low_x - 1 :]) < 0))
    P_low = P & ((1 << L) - 1)
    h_P = hv >> 1
    C_val = (P_low + h_P) >> L
    y0, _, w_bm = main_m(q, u, m, mux_stop=ms)
    y_bad = int(np.sum((y0[skip_low_x - 1 :] < (1 << 25)) | (y0[skip_low_x - 1 :] >= (1 << 26))))
    hP_rng = [int(h_P[skip_low_x - 1 :].min()), int(h_P[skip_low_x - 1 :].max())]
    C_rng = [int(C_val[skip_low_x - 1 :].min()), int(C_val[skip_low_x - 1 :].max())]
    if not u_ok or sgn_bad or w_bm or y_bad:
        print(f"  SKIP {label:28s} L={L} d={depth_u:2d} sh={shift:+d} {cub:4s} ms={ms} hP={hP_rng} C={C_rng} bad=[s{sgn_bad},b{w_bm},y{y_bad},u{int(not u_ok)}]", flush=True)
        return None
    w0 = observable_std(y0, k)
    m33, ch33, wx33, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=skip_low_x)
    m32, ch32, _, _ = solve_lp_exact(w0, target, tol, n_rot=32, skip_low_x=skip_low_x) if m33 > 0 else (-1, 999.0, -1, None)

    y1, _, _ = main_m(q, u ^ 1, m, mux_stop=ms)
    wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
    m33r, ch33r, wx33r, d33r = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=skip_low_x)
    if d33r is not None and m33r > -20_000_000:
        wb2, _ = relaxed_best_w(y0, y1, k, target, tol, d33r)
        m33r2, ch33r2, _, _ = solve_lp_exact(wb2, target, tol, n_rot=33, skip_low_x=skip_low_x)
        if m33r2 > m33r:
            m33r, ch33r, wb = m33r2, ch33r2, wb2
    m32r, ch32r, _, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=skip_low_x) if m33r > 0 else (-1, 999.0, -1, None)

    rec = dict(
        label=label, m=m, L=L, d=depth_u, sh=shift, cub=cub, ms=ms,
        hP=hP_rng, C=C_rng,
        raw33=int(m33), ch33=round(ch33, 2), raw32=int(m32), ch32=round(ch32, 2),
        rel33=int(m33r), ch33r=round(ch33r, 2), rel32=int(m32r), ch32r=round(ch32r, 2),
        wx33=int(wx33),
    )
    tag = "WIN " if m33r > 0 else "FAIL"
    print(
        f"  {tag} {label:28s} L={L} d={depth_u:2d} sh={shift:+d} {cub:4s} ms={ms} "
        f"hP={str(hP_rng):10s} C={str(C_rng):7s} | "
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
    # Note: for P^code, x=4 (k=9) has P = 130816 (even); P ^ 2 = 130818 overflows U at sh=-2!
    # Wait: what if k=9 uses code=1 (P^1 = 130817 -> stays <= 130817!) and k=8 uses code=2, or sh=-3?!
    # Test CODE=(0, 1, 2) AND CODE=(0, 2, 1) on P!
    kc_012 = np.where(k8 >= 7, np.array([0, 1, 2])[np.clip(k8 - 7, 0, 2)], 0)
    kc_021 = np.where(k8 >= 7, np.array([0, 2, 1])[np.clip(k8 - 7, 0, 2)], 0)

    results = []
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
    ]
    d1_c = {}
    P_map = {}

    print("=== PART A: m=8 ALL FRONTENDS AT L=8, d=11, sh=-3, none (ALL x=4..3,133,452, P^CODE(0,1,2)) ===", flush=True)
    for f_name, F1, au, F2, mu in frontends:
        if (F1, au) not in d1_c:
            _, D, w1 = div1_fast(q8, dl8, 8, F1=F1, adapt_upto=au)
            d1_c[(F1, au)] = (D, w1)
        D, w1 = d1_c[(F1, au)]
        _, P, w2 = div2_fast(q8, D, 8, F2=F2, mux_upto=mu)
        assert w1 == 0 and w2 == 0
        P_map[f_name] = P
        r = test_one(f_name, q8, k8, P ^ kc_012, 8, 8, 11, -3, "none", 3, target, tol, skip_low_x=4)
        if r:
            results.append(r)

    print("\n=== PART B: m=8 DEPTH / SHIFT / L / CUBIC / MUX_STOP ON TOP FRONTENDS ===", flush=True)
    for f_name in ("F1=5_au14 + F2=1_mux17", "F1=5_au14 + F2=1_dm1", "F1=4_au14 + F2=1_mux17", "F1=4_au14 + F2=1_dm1", "F1=5_au14 + F2=0_mux17"):
        P = P_map[f_name] ^ kc_012
        for L, d_u, sh, cub, ms in [
            (8, 11, -3, "none", 2),
            (8, 11, -3, "none", 1),
            (8, 11, -4, "none", 3),
            (8, 11, -3, "1bit", 3),
            (8, 10, -3, "none", 3),
            (8, 12, -2, "none", 3),
            (8, 12, -3, "none", 3),
            (7, 11, -3, "none", 3),
            (9, 11, -3, "none", 3),
        ]:
            r = test_one(f_name, q8, k8, P, 8, L, d_u, sh, cub, ms, target, tol, skip_low_x=4)
            if r:
                results.append(r)

    print("\n=== PART C: m=9 FULL 3.13M SCREEN (ALL x=4..3,133,452, P^CODE(0,1,2)) ===", flush=True)
    k9, n9, q9, dl9 = norm_root_m(x, 9)
    kc9 = np.where(k9 >= 7, np.array([0, 1, 2])[np.clip(k9 - 7, 0, 2)], 0)
    for f_name, F1, au, F2, mu in [
        ("m9 F1=5_au13 + F2=1_mux16", 5, 13, 1, 16),
        ("m9 F1=5_au13 + F2=1_dm1",   5, 13, 1, 0),
        ("m9 F1=5_au13 + F2=0_mux16", 5, 13, 0, 16),
        ("m9 F1=5_au13 + F2=0_dm1",   5, 13, 0, 0),
        ("m9 F1=4_au13 + F2=1_mux16", 4, 13, 1, 16),
        ("m9 F1=4_au13 + F2=1_dm1",   4, 13, 1, 0),
        ("m9 F1=4_au0  + F2=1_dm1",   4, 0,  1, 0),
        ("m9 F1=4_au13 + F2=0_mux16", 4, 13, 0, 16),
    ]:
        _, D9, w1 = div1_fast(q9, dl9, 9, F1=F1, adapt_upto=au)
        _, P9, w2 = div2_fast(q9, D9, 9, F2=F2, mux_upto=mu)
        assert w1 == 0 and w2 == 0
        for L, d_u, sh in [(7, 9, -2), (8, 9, -2), (8, 9, -3)]:
            r = test_one(f_name, q9, k9, P9 ^ kc9, 9, L, d_u, sh, "none", 3, target, tol, skip_low_x=4)
            if r:
                results.append(r)

    (HERE / "phase1_winners.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nFinished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
