# SPDX-License-Identifier: Apache-2.0
"""Test whether DIV1_lin (delta/d) unlocks DIV2_dm1 (-24T) or F2=0 (-30T) on m=8 (and m=7)!
Also tests practical truncated (3/2)p^2 + 1-bit cubic FIVE for m=8, AND true relaxed LP."""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import load_reference, norm_root_m, main_m, MAX_X
from phase1_clean_sweep import observable_std
from phase1_m8_sweep_v2 import solve_lp_exact, relaxed_best_w
from test_div1_lin_m8 import h_taylor_exact
from test_div1_lin_exact import div1_lin_exact
from test_div1_lin_nowrap import div2_scaled


def h_taylor_circuit(m, L, depth_u=11, shift=-2, cub="1bit"):
    """Practical hardware-realizable (3/2)P^2/2^25 + cubic table for m=8!
    (3/2)*P^2/2^25 = 768 - sum_{i<j} (z_i ^ z_j) * (2^(11-i-j) + 2^(10-i-j)).
    """
    P_bits = 26 - m
    B = P_bits - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    top_exp = 2 * P_bits - 27  # 9 for m=8 -> 512, 3/2*512 = 768
    w = np.full_like(t, 3 << (top_exp - 1))
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            # 1* term: 2^(top_exp + 2 - i - j)
            e1 = (top_exp + 2) - i - j
            if e1 >= (top_exp + 2 - depth_u) and e1 >= 0:
                w = w - ((z(i) ^ z(j)) << e1)
            # 1/2* term: 2^(top_exp + 1 - i - j)
            e2 = (top_exp + 1) - i - j
            if e2 >= (top_exp + 2 - depth_u) and e2 >= 0:
                w = w - ((z(i) ^ z(j)) << e2)

    if cub == "1bit":
        # (5/2)p^3 max = 2.49 U-units -> 2 * sign(t) when |t| >= 0.75 * 2^(B-1) (1 AND: A & B!)
        mag = np.where(t < 0, ~t, t)
        top2 = mag >> (B - 3)
        c_val = np.where(top2 >= 3, 2 * (1 - 2 * (t < 0).astype(np.int64)), 0)
    elif cub == "2bit":
        p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
        c_val = np.rint(2.5 * p_mid**3 / (2.0**51)).astype(np.int64)
    else:
        c_val = np.zeros_like(t)

    h = w + c_val + shift
    h = np.clip(h, 0, (1 << P_bits) - 2)
    h ^= (h ^ t) & 1
    return h


def test_case(name, q, k, P, m, L, h, ms, target, tol):
    P_bits = 26 - m
    B = P_bits - L
    T = P >> L
    hv = h[T + (1 << (B - 1))]
    u = 2 * P + hv
    u_lim = 1 << P_bits
    uo = int(np.sum((u[3:] < -u_lim) | (u[3:] >= u_lim)))
    if uo > 0:
        hv = np.where(u >= u_lim, hv - 4, hv)
        u = 2 * P + hv
    hP = hv >> 1
    C_val = ((P & ((1 << L) - 1)) + hP) >> L
    y0, _, w_bm = main_m(q, u, m, mux_stop=ms)
    yb = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
    if w_bm or yb:
        print(f"  SKIP {name:38s} L={L} ms={ms} w_bm={w_bm} yb={yb}", flush=True)
        return
    w0 = observable_std(y0, k)
    m33, ch33, _, d33 = solve_lp_exact(w0, target, tol, n_rot=33, skip_low_x=4)
    y1, _, _ = main_m(q, u ^ 1, m, mux_stop=ms)
    # 3 alternating passes of relaxed_best_w!
    wb, _ = relaxed_best_w(y0, y1, k, target, tol, d33)
    m33r, ch33r, _, d33r = solve_lp_exact(wb, target, tol, n_rot=33, skip_low_x=4)
    for _ in range(2):
        if d33r is None:
            break
        wb2, _ = relaxed_best_w(y0, y1, k, target, tol, d33r)
        m2, c2, _, d2 = solve_lp_exact(wb2, target, tol, n_rot=33, skip_low_x=4)
        if m2 > m33r:
            m33r, ch33r, d33r, wb = m2, c2, d2, wb2
        else:
            break
    m32r, ch32r, _, _ = solve_lp_exact(wb, target, tol, n_rot=32, skip_low_x=4) if m33r > 0 else (-1, 999.0, -1, None)
    tag = "WIN!" if m33r > 0 else "FAIL"
    print(
        f"  {tag} {name:38s} L={L} ms={ms} hP=[{int(hP[3:].min()):3d},{int(hP[3:].max()):3d}] C=[{int(C_val[3:].min())},{int(C_val[3:].max())}] | "
        f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) | REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
        flush=True,
    )


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # 1. m=8 DIV1_lin (F1=5 & F1=4, rows=17) x DIV2 (mux17, mux15, dm1, F2=0 mux17, F2=0 dm1)!
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    print("=== m=8 DIV1_lin (rows=17, D=18b) x DIV2 VARIANTS ===", flush=True)
    _, D8_5, w1_5, _ = div1_lin_exact(q8, dl8, 8, F1=5, rows=17)
    _, D8_4, w1_4, _ = div1_lin_exact(q8, dl8, 8, F1=4, rows=17)
    assert not w1_5 and not w1_4

    h8_ex8 = h_taylor_exact(8, 8)
    h8_ex9 = h_taylor_exact(8, 9)
    h8_c11_8 = h_taylor_circuit(8, 8, depth_u=11, shift=-4, cub="1bit")
    h8_c11_9 = h_taylor_circuit(8, 9, depth_u=11, shift=-4, cub="1bit")
    h8_c11_0 = h_taylor_circuit(8, 8, depth_u=11, shift=-4, cub="none")

    for d1_tag, D in [("F1=5", D8_5), ("F1=4", D8_4)]:
        for d2_tag, F2, mu in [
            ("F2=1_mux17", 1, 17),
            ("F2=1_mux15", 1, 15),
            ("F2=1_dm1",   1, 0),
            ("F2=0_mux17", 0, 17),
            ("F2=0_dm1",   0, 0),
        ]:
            _, P, w2 = div2_scaled(q8, D, 8, 18, 0, F2=F2, mux_upto=mu)
            if w2:
                print(f"  WRAPS {d1_tag} + {d2_tag}: w2={w2}", flush=True)
                continue
            test_case(f"{d1_tag}+{d2_tag} [h_ex]", q8, k8, P, 8, 8, h8_ex8, 3, target, tol)
            if d1_tag == "F1=5" and d2_tag in ("F2=1_mux17", "F2=1_dm1", "F2=0_mux17"):
                test_case(f"{d1_tag}+{d2_tag} [h_ex]", q8, k8, P, 8, 9, h8_ex9, 3, target, tol)
                test_case(f"{d1_tag}+{d2_tag} [d11+1b]", q8, k8, P, 8, 8, h8_c11_8, 2, target, tol)
                if d2_tag == "F2=1_dm1":
                    test_case(f"{d1_tag}+{d2_tag} [d11+0c]", q8, k8, P, 8, 8, h8_c11_0, 2, target, tol)
                    test_case(f"{d1_tag}+{d2_tag} [d11+1b]", q8, k8, P, 8, 9, h8_c11_9, 2, target, tol)

    # 2. Quick check m=7 DIV1_lin (rows=18, F1=5) x DIV2_dm1 & F2=0!
    print("\n=== m=7 DIV1_lin (rows=18, D=19b, F1=5) x DIV2 VARIANTS ===", flush=True)
    k7, n7, q7, dl7 = norm_root_m(x, 7)
    _, D7_5, w1_7, _ = div1_lin_exact(q7, dl7, 7, F1=5, rows=18)
    assert not w1_7
    h7_ex7 = h_taylor_exact(7, 7)
    h7_ex8 = h_taylor_exact(7, 8)
    for d2_tag, F2, mu in [("F2=1_mux18", 1, 18), ("F2=1_dm1", 1, 0), ("F2=0_mux18", 0, 18)]:
        _, P7, w2 = div2_scaled(q7, D7_5, 7, 19, 0, F2=F2, mux_upto=mu)
        if w2:
            print(f"  WRAPS m7 {d2_tag}: w2={w2}", flush=True)
            continue
        test_case(f"m7 F1=5+{d2_tag} [h_ex]", q7, k7, P7, 7, 7, h7_ex7, 3, target, tol)
        test_case(f"m7 F1=5+{d2_tag} [h_ex]", q7, k7, P7, 7, 8, h7_ex8, 3, target, tol)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
