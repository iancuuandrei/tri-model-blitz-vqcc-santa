# SPDX-License-Identifier: Apache-2.0
"""TEST ALL THREE UNTESTED -10 to -20 T LEVERS ON Q = 36, m = 7, L = 6:
  1. F1 = 4 (dm1 & mux) + D2_m18 / m17 / dm1 (frontends down to 453-475 T!!)
  2. F1 = 5 HYBRID (mux up to j = 11..16, dm1 after!) + D2_dm1 (235.0 T!) -> frontends 476-488 T!!
  3. True 32-rotation phase (w & ~1, drop_bit0=True -> -7 to -11 T!!) on F5_dm1+D2_m18, F6_dm1+D2_m16, & hybrids!
  4. Exact council58/skip FIVE vs LIFT vs RECOVER breakdown for reference!
"""
from __future__ import annotations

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
PAIRCOST = ARCH / "paircost"
for _p in (PAIRCOST, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute
from synth_lift_l6_arith import make_hp_s1024_jt6


def div1_lin_hybrid(q, delta, rows=18, F1=5, mux_upto=10, j_center="1ms"):
    """Exact DIV1_lin matching phase1_deep.div1_lin_tuned, with mux for j <= mux_upto and dm1 after!"""
    d_bits = 15; t0 = 6; d = 2 * q + 1; p_cut = -(F1 - 1)
    V = ps.wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t; cin = 0; ext = 0
        elif t == p_cut - 1:
            p = p_cut; cin = s[j] if j_center == "s" else (1 - s[j]); ext = 0
        elif t == p_cut - 2:
            p = p_cut; cin = (d >> 1) & 1; ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2)) if j <= mux_upto else dig_d(p - 1)
            ext = (s[j - 1] ^ (q & 1)) if (t == p_cut - 3) else 0
        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = ps.wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)
    W1 = rows + 1
    D = (1 - s[1]) << (W1 - 1)
    for j in range(2, W1 + 1):
        D = D + (s[j] << (W1 - j))
    return ps.wrap(D, W1), wraps


def main():
    t0 = time.time()
    # 0. Quick check: skip's exact FIVE / LIFT / RECOVER breakdown!
    from core import Tape; import folded
    c = Tape(36); c.reclaim(range(22, 29))  # 7 free (skip entry to FIVE!)
    folded.h1(c, list(range(19)))
    print("=== 0. EXACT council58/skip FIVE / LIFT / RECOVER BREAKDOWN ===", flush=True)
    for nm, n, g, tf, tr in c.summary():
        print(f"  {nm:10s}: fwd={tf:6.2f} rev={tr:6.2f} TOT={tf+tr:6.2f} T", flush=True)

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)
    mask7 = (k <= 7)

    # Sanity-verify div1_lin_hybrid matches phase1_deep.div1_lin_tuned EXACTLY!
    D_ref_dm1, _ = pd.div1_lin_tuned(q[:5000], delta[:5000], 18, 5, "dm1", "1ms")
    D_ref_mux, _ = pd.div1_lin_tuned(q[:5000], delta[:5000], 18, 5, "mux", "1ms")
    D_h_dm1, _ = div1_lin_hybrid(q[:5000], delta[:5000], 18, 5, 0, "1ms")
    D_h_mux, _ = div1_lin_hybrid(q[:5000], delta[:5000], 18, 5, 18, "1ms")
    print(f"Sanity hybrid dm1 exact={np.array_equal(D_ref_dm1, D_h_dm1)}, mux exact={np.array_equal(D_ref_mux, D_h_mux)}", flush=True)

    # Load BOTH exact L=6 h_P AND realizable S1024_jt6!
    L = 6; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    hp_ex = np.minimum(np.rint((2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)).astype(np.int64), 1528)
    hp_jt6 = make_hp_s1024_jt6()

    print("\n=== 1. F1=4 & F1=5-HYBRID + D2_dm1 / D2_m18 + 32-ROT (w & ~1) SCREEN ===", flush=True)
    # Test grid: (label, F1, d1_mux_upto, d2_mu, est_cost)
    grid = [
        ("F4_dm1 + D2_m18",  4,  0, 18, 470.0),
        ("F4_mux + D2_dm1",  4, 18,  0, 470.0),
        ("F4_mux + D2_m18",  4, 18, 18, 487.0),
        ("F5_m15 + D2_dm1",  5, 15,  0, 480.0),
        ("F5_m16 + D2_dm1",  5, 16,  0, 483.0),
        ("F5_m17 + D2_dm1",  5, 17,  0, 486.0),
        ("F5_mux + D2_dm1",  5, 18,  0, 493.5),
        ("F5_dm1 + D2_m17",  5,  0, 17, 487.0),
        ("F5_dm1 + D2_m18",  5,  0, 18, 489.0),
        ("F6_dm1 + D2_m16",  6,  0, 16, 503.0),
    ]
    for lbl, F1, m1u, mu2, est_c in grid:
        D, w1 = div1_lin_hybrid(q, delta, 18, F1, m1u, "1ms")
        if w1:
            print(f"  {lbl:18s} ({est_c:5.1f}T): DIV1 WRAP {w1}", flush=True)
            continue
        m2 = "dm1" if mu2 == 0 else "mux"
        P_raw, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, m2, "1ms", mu2)
        if w2:
            print(f"  {lbl:18s} ({est_c:5.1f}T): DIV2 WRAP {w2}", flush=True)
            continue
        P = P_raw ^ code_k  # cP!
        T = P >> 6
        for hname, hp in [("EX6", hp_ex), ("JT6", hp_jt6)]:
            H = P + hp[T + 4096]
            if int(H.max()) > 262143 or int(np.sum((H ^ P) < 0)) > 0:
                continue
            U = (H << 1) | (T & 1)
            e7 = (U - u_id)[mask7]
            sp7 = float(e7.max() - e7.min())
            if sp7 > 16.5:
                print(f"  {lbl:18s} {hname}: SKIP sp7={sp7:.2f}", flush=True)
                continue
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            # True 32-rot (w & ~1)!
            w0_32 = w0 & ~1; w1_32 = w1 & ~1
            e0_32 = ((w0_32.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1_32 = ((w1_32.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med32 = int(np.median(e0_32))
            wb32 = np.where(np.abs(e1_32 - med32) < np.abs(e0_32 - med32), w1_32, w0_32)
            mr32, chr32, _ = ps.solve_lp_exact(wb32, off, target, tol, 32)
            print(
                f"  {lbl:18s} ({est_c:5.1f}T) {hname} sp7={sp7:5.2f} | "
                f"R33={mr33/1e6:+6.1f}M({chr33:5.1f}T)  R32={mr32/1e6:+6.1f}M({chr32:5.1f}T) | "
                f"F+Ph33={est_c+chr33:6.1f} F+Ph32={est_c+chr32:6.1f}",
                flush=True,
            )
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
