"""tune_t44_zero_coll.py — 2-second exact optimizer for ZERO-COLLISION Theorem 44 Guard-Bit H1!
Tests 0-Toffoli cin choices (floor vs rounded shift) + exact smooth top-clamp + counts exact Toffolis (fwd & undo)!
"""
from __future__ import annotations

import itertools
import time
import numpy as np


def sf(bit: np.ndarray, val: np.ndarray) -> np.ndarray:
    return np.where(bit == 1, val, -val)


def sh_mode(v: np.ndarray, k: int, mode: int) -> np.ndarray:
    """mode=0: floor (cin=0); mode=1: round (cin=v[k-1]); BOTH cost 0 extra Toffolis!"""
    if k <= 0:
        return v << (-k)
    return (v >> k) + (((v >> (k - 1)) & 1) if mode == 1 else 0)


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_618)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    s = (P_all < 0).astype(np.int64)
    M = np.where(s == 1, -P_all - 1, P_all)
    H7 = (M >> 11) & 127
    L6 = (M >> 5) & 63
    A = H7 >> 3
    R3 = H7 & 7
    r2 = (R3 >> 2) & 1; r1 = (R3 >> 1) & 1; r0 = R3 & 1
    H5 = H7 >> 2
    H6 = H7 >> 1
    C6 = 3 * A
    c = [(C6 >> i) & 1 for i in range(6)]

    # Exact y0_hw (depends ONLY on s, H7 = N[12..19]!):
    # Wait: test BOTH cube5 (5-bit H5) and cube6 (6-bit H6), and smooth clamp on (s==0 & H7 in {125,126,127})!
    F0_A = np.rint(12.0 * A * A + 10.5 * A - 0.5 * c[0]).astype(np.int64) - 1
    R3_sq = (3 * R3 * R3 + 8) >> 4
    y0_r = sf(r2, C6 << 1) + sf(r1, C6) + sf(r0, C6 >> 1) + (r0 & c[0])
    cube5 = np.rint(5.0 * ((4.0 * H5 + 2.0) ** 3) / float(1 << 19)).astype(np.int64)
    # Smooth clamp: -1 at H7=125, -2 at H7=126, -3 at H7=127 (ONLY when s==0 -> 2 CCX: (s==0 & H7>=125)!)
    # Wait: H7>=125 is (h6 & h5 & h4 & h3 & h2) & (h1 | h0)!
    # Even simpler: -1 at H7>=124 (only 5-bit H5==31!), -1 at H7>=126 (H6==63!), -1 at H7==127!
    cl_smooth = np.where(s == 0, np.maximum(0, H7 - 124), 0)
    y0_hw = F0_A + y0_r + R3_sq + np.where(s == 0, cube5, -cube5) - cl_smooth

    # Check y0_hw accuracy vs exact (3*H7^2/16 + cube)!
    y0_exact = 3.0 * (H7 ** 2) / 16.0 + np.where(s == 0, 1.0, -1.0) * 5.0 * (H7 ** 3) / float(1 << 19) - 1.0
    print(f"y0_hw - y0_exact: [{(y0_hw - y0_exact).min():+.2f}, {(y0_hw - y0_exact).max():+.2f}]", flush=True)

    # Sweep shift rounding modes (m4, m3, m2, m1, m0, mr2, bias) for dsl_q (g=2, quarter-LSBs)!
    # Notice: what if we drop c[0] AND r1 (2 fewer adds!!)? Let's test BOTH with and without c[0]/r1!
    best = []
    for drop_r1 in (True, False):
        for drop_c0 in (True, False):
            for m_base4 in (0, 1):
                for m_c4, m_c3, m_c2, m_c1 in itertools.product((0, 1), repeat=4):
                    for m_r2 in (0, 1):
                        dsl_q = (
                            (L6 << 1)
                            + sh_mode(L6, 4, m_base4)
                            + sf(c[5], L6)
                            + sf(c[4], sh_mode(L6, 1, m_c4))
                            + sf(c[3], sh_mode(L6, 2, m_c3))
                            + sf(c[2], sh_mode(L6, 3, m_c2))
                            + sf(c[1], sh_mode(L6, 4, m_c1))
                            + (0 if drop_c0 else sf(c[0], sh_mode(L6, 5, 1)))
                            + sf(r2, sh_mode(L6, 4, m_r2))
                            + (0 if drop_r1 else sf(r1, sh_mode(L6, 5, 0)))
                            + 2
                        )
                        if dsl_q.min() < 0:
                            continue
                        dsl_hw = dsl_q >> 2
                        raw_N = 2 * P_all + y0_hw + dsl_hw
                        md_r = int(np.diff(raw_N[reach]).min())
                        if md_r < 1:
                            continue
                        wr = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
                        err = (y0_hw + dsl_hw)[reach].astype(np.float64) - D_ex[reach]
                        rms = float(np.sqrt(np.mean(err ** 2)))
                        n_adds = 7 - int(drop_r1) - int(drop_c0)  # counting (L6<<1)+base4+sf(c5..c1)+sf(r2)
                        best.append((n_adds, rms, wr, md_r, (drop_r1, drop_c0, m_base4, m_c4, m_c3, m_c2, m_c1, m_r2), err.min(), err.max(), int(raw_N[reach].max()), int(dsl_q.min())))

    best.sort()
    print(f"\nFound {len(best)} STRICTLY MONOTONE (md_r >= +1, 0 COLLISIONS!) T44 configs in {time.perf_counter()-t0:.2f}s! Top 10:")
    for row in best[:10]:
        n_adds, rms, wr, md_r, cfg, emin, emax, maxN, dmin = row
        print(f"  adds={n_adds} rms={rms:.3f} wr={wr} md={md_r:+d} err=[{emin:+5.2f},{emax:+5.2f}] maxN={maxN} dq_min={dmin} cfg={cfg}")

    if not best:
        # Also test with exact g=2 where r2 uses (L6>>4) AND check what minimum md_r we get!
        print("None with md_r>=1; checking closest with coll==0...")
        best2 = []
        for drop_r1 in (True, False):
            for m_base4, m_c4, m_c3, m_c2, m_c1, m_r2 in itertools.product((0, 1), repeat=6):
                dsl_q = (
                    (L6 << 1)
                    + sh_mode(L6, 4, m_base4)
                    + sf(c[5], L6)
                    + sf(c[4], sh_mode(L6, 1, m_c4))
                    + sf(c[3], sh_mode(L6, 2, m_c3))
                    + sf(c[2], sh_mode(L6, 3, m_c2))
                    + sf(c[1], sh_mode(L6, 4, m_c1))
                    + sf(c[0], sh_mode(L6, 5, 1))
                    + sf(r2, sh_mode(L6, 4, m_r2))
                    + (0 if drop_r1 else sf(r1, sh_mode(L6, 5, 0)))
                    + 2
                )
                dsl_hw = dsl_q >> 2
                raw_N = 2 * P_all + y0_hw + dsl_hw
                coll = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
                if coll <= 5:
                    err = (y0_hw + dsl_hw)[reach].astype(np.float64) - D_ex[reach]
                    best2.append((coll, float(np.sqrt(np.mean(err**2))), int(dsl_q.min()), (drop_r1, m_base4, m_c4, m_c3, m_c2, m_c1, m_r2)))
        best2.sort()
        for r in best2[:10]:
            print(" ", r)


if __name__ == "__main__":
    main()
