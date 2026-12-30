# SPDX-License-Identifier: Apache-2.0
"""Test the exact information-theoretic ceiling (h_ex(T), d=12, L=7/8) for m=8 and m=9,
AND test exact Tape(36) gate costs for every stage of m=8 and m=9 vs m=7 (council58/skip)."""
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


def h_exact_mid(m, L, parity_force=True):
    """Exact optimal rounded f(P_mid) = P_mid^2/2^25 + P_mid^3/2^51 for every bin T."""
    P_bits = 26 - m
    B = P_bits - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    h = np.rint(p_mid**2 / (2.0**25) + p_mid**3 / (2.0**51)).astype(np.int64)
    # Clamp max to prevent u >= 2^P_bits overflow on P=130816 (max h <= 509 for m=8, 127 for m=9)
    h = np.clip(h, 0, (1 << (2 * P_bits - 27)) - 3)
    if parity_force:
        h ^= (h ^ t) & 1
    return h


def eval_h(label, q, k, P, m, L, h, ms, target, tol):
    P_bits = 26 - m
    B = P_bits - L
    T = P >> L
    hv = h[T + (1 << (B - 1))]
    u = 2 * P + hv
    P_low = P & ((1 << L) - 1)
    h_P = hv >> 1
    C_val = (P_low + h_P) >> L
    y0, _, w_bm = main_m(q, u, m, mux_stop=ms)
    u_ok = (u[3:].min() >= -(1 << P_bits)) and (u[3:].max() < (1 << P_bits))
    y_bad = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
    sgn_bad = int(np.sum((u[3:] ^ P[3:]) < 0))
    if not u_ok or y_bad or w_bm or sgn_bad:
        print(f"  SKIP {label:32s} L={L} ms={ms} bad=[s{sgn_bad},b{w_bm},y{y_bad},u{int(not u_ok)}]", flush=True)
        return
    w0 = observable_std(y0, k)
    m33, ch33, _, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=4)
    y1, _, _ = main_m(q, u ^ 1, m, mux_stop=ms)
    wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
    m33r, ch33r, _, d33r = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=4)
    m32r, ch32r, _, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=4) if m33r > 0 else (-1, 999.0, -1, None)
    tag = "WIN!" if m33r > 0 else "FAIL"
    print(
        f"  {tag} {label:32s} L={L} ms={ms} hP=[{int(h_P[3:].min()):3d},{int(h_P[3:].max()):3d}] C=[{int(C_val[3:].min())},{int(C_val[3:].max())}] | "
        f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) | REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
        flush=True,
    )


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # 1. Exact ceiling for m=8 with h_exact_mid(8, L=8) AND L=7!
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    print("=== m=8 EXACT MIDPOINT CEILING h_ex(T) (NO TRUNCATION OR CUBIC ERROR!) ===", flush=True)
    h8_L8 = h_exact_mid(8, 8)
    h8_L7 = h_exact_mid(8, 7)
    h8_d12 = h_spec_m(8, 8, 12, shift=-1, cubic_mode="none")
    h8_d12 = np.clip(h8_d12, 0, 509); h8_d12 ^= (h8_d12 ^ np.arange(-512, 512)) & 1

    configs_m8 = [
        ("F1=5_au14 + F2=1_mux17", 5, 14, 1, 17),
        ("F1=5_au14 + F2=1_dm1",   5, 14, 1, 0),
        ("F1=5_au14 + F2=0_mux17", 5, 14, 0, 17),
        ("F1=5_au14 + F2=0_dm1",   5, 14, 0, 0),
        ("F1=5_au0  + F2=1_mux17", 5, 0,  1, 17),
        ("F1=4_au14 + F2=1_mux17", 4, 14, 1, 17),
        ("F1=4_au14 + F2=1_dm1",   4, 14, 1, 0),
        ("F1=4_au14 + F2=0_mux17", 4, 14, 0, 17),
    ]
    d1c = {}
    for name, F1, au, F2, mu in configs_m8:
        if (F1, au) not in d1c:
            d1c[(F1, au)] = div1_fast(q8, dl8, 8, F1=F1, adapt_upto=au)[1]
        _, P, _ = div2_fast(q8, d1c[(F1, au)], 8, F2=F2, mux_upto=mu)
        eval_h(name + " [h_ex]", q8, k8, P, 8, 8, h8_L8, 3, target, tol)
        if name in ("F1=5_au14 + F2=1_dm1", "F1=4_au14 + F2=1_mux17", "F1=5_au14 + F2=0_mux17"):
            eval_h(name + " [h_ex]", q8, k8, P, 8, 7, h8_L7, 3, target, tol)
        if name in ("F1=5_au14 + F2=1_mux17", "F1=4_au14 + F2=1_mux17", "F1=5_au14 + F2=1_dm1"):
            eval_h(name + " [d12]", q8, k8, P, 8, 8, h8_d12, 3, target, tol)

    # 2. Exact ceiling for m=9 with h_exact_mid(9, L=8) AND L=7!
    print("\n=== m=9 EXACT MIDPOINT CEILING h_ex(T) ===", flush=True)
    k9, n9, q9, dl9 = norm_root_m(x, 9)
    h9_L8 = h_exact_mid(9, 8)
    h9_L7 = h_exact_mid(9, 7)
    for name, F1, au, F2, mu in [
        ("m9 F1=5_au13 + F2=1_mux16", 5, 13, 1, 16),
        ("m9 F1=5_au13 + F2=1_dm1",   5, 13, 1, 0),
        ("m9 F1=5_au13 + F2=0_mux16", 5, 13, 0, 16),
        ("m9 F1=4_au13 + F2=1_mux16", 4, 13, 1, 16),
        ("m9 F1=4_au13 + F2=1_dm1",   4, 13, 1, 0),
    ]:
        D9 = div1_fast(q9, dl9, 9, F1=F1, adapt_upto=au)[1]
        _, P9, _ = div2_fast(q9, D9, 9, F2=F2, mux_upto=mu)
        eval_h(name + " [h_ex]", q9, k9, P9, 9, 8, h9_L8, 3, target, tol)
        if "F1=5" in name or "F1=4_au13 + F2=1_mux16" in name:
            eval_h(name + " [h_ex]", q9, k9, P9, 9, 7, h9_L7, 3, target, tol)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
