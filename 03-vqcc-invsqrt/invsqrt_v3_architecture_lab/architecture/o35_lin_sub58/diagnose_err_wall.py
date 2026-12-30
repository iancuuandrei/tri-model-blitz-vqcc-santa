# SPDX-License-Identifier: Apache-2.0
"""Fast 15-second ablation separating H_sq truncation error (k15, k16, k17) from H_cubic error
(exact_c, oct8_m9, 4q_3and_m9, walsh12, binom_6bit) on 664T_L7, 649T_L7, 646T_L7, and 630T_L6!"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
from screen_v2 import z_bits
from phase1_screen import eval_relaxed_m6, MAX_X


def test_H(label, db, L, fT, H_tab, ref_arr, tol):
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    hn = 1 << (20 - L - 1)
    u = 2 * p + 2 * H_tab[(p >> L) + hn]
    ovf = int(np.sum(u > 1048574))
    u = np.minimum(u, 1048574)
    w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
    for lo in range(0, MAX_X, 262144):
        sl = slice(lo, min(MAX_X, lo + 262144))
        y0, _ = E.main_m(q[sl], u[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
        y1, _ = E.main_m(q[sl], u[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
    mr, _, mrel, ch, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
    bud = 58000.0 / 35.0 - (fT + 500.50 + ch)
    tag = "WIN!" if mrel > 0 else "FAIL"
    print(f"  {tag} {label:42s} ovf={ovf:2d} | raw={mr/1e6:+6.1f}M | REL33={mrel/1e6:+6.1f}M({ch:6.2f}T) | BUD={bud:6.2f}T", flush=True)


def build_H_sq_trunc(Z, L, max_ij):
    """Exact (3/2)*H_sq_1 keeping ALL pairs i+j <= max_ij (float64, zero rounding yet)."""
    B = len(Z) - 1
    hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    val = np.full(len(t_grid), 6144.0, dtype=np.float64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= max_ij:
                val -= 3.0 * (2.0 ** (13 - i - j)) * (Z[i] ^ Z[j])
    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_sq_ex = 1.5 * (2.0**26) * (pf ** 2)
    leg = np.abs(t_grid) <= (520224 >> L)
    diff = H_sq_ex[leg] - val[leg]
    val += 0.5 * (diff.min() + diff.max())
    err = val[leg] - H_sq_ex[leg]
    return val, float(np.abs(err).max())


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]

    db_664 = np.load(HERE / "db_f5muxs_d2m19s.npy", mmap_mode="r")
    db_649 = np.load(HERE / "db_f5muxs_d2dm1s.npy", mmap_mode="r")
    db_630 = np.load(HERE / "db_f5dm1s_d2dm1s.npy", mmap_mode="r")

    for tag, db, fT, L in [
        ("664T_L7", db_664, 664.5, 7),
        ("649T_L7", db_649, 649.0, 7),
        ("630T_L6", db_630, 630.5, 6),
    ]:
        B = 20 - L; hn = 1 << (B - 1)
        t_grid = np.arange(-hn, hn, dtype=np.int64)
        Z = z_bits(t_grid, B)
        p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        H_sq_ex = 1.5 * (2.0**26) * (pf ** 2)
        H_c_ex = (2.5 * (pf ** 3) + (35.0 / 8.0) * (pf ** 4)) * (2.0**26)
        H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)

        print(f"\n=== ABLATION: {tag} (L={L}, FRONT={fT:.1f}T) ===", flush=True)
        # 1) Exact cubic + truncated H_sq (max_ij = 15, 16, 17, 18, exact)
        for mij in (15, 16, 17, 18):
            hsq, e_sq = build_H_sq_trunc(Z, L, mij)
            H_tab = np.rint(hsq + H_c_ex).astype(np.int64)
            test_H(f"H_sq(ij<={mij}, err={e_sq:.2f}H) + EXACT_cub", db, L, fT, H_tab, ref_arr, tol)

        # 2) Exact H_sq + approximate cubic (binom 7-bit, oct8 exact float, walsh12 exact float)
        # 7-bit binomial cubic (from neon58_short/full_domain_verify.py!)
        sgn = np.where(t_grid < 0, -1, 1)
        mag = np.where(t_grid < 0, ~t_grid, t_grid)
        M7 = mag >> (B - 1 - 7)  # top 7 bits!
        H3 = M7 >> 4; R4 = M7 & 15; r = 2 * R4 + 1
        c3_num = 5 * (32 * (H3 ** 3) + 3 * (H3 ** 2) * r) + ((15 * H3 * (r ** 2) + 16) >> 5)
        c3_bin7 = sgn * ((c3_num + 256) >> 9)  # in U-units -> >> 1 for H-units!
        H4 = M7 >> 3
        c4_bin = (35 * ((2 * H4 + 1) ** 4) + (1 << 22)) >> 23  # U-units
        H_bin7 = (c3_bin7 + c4_bin) / 2.0
        leg = np.abs(t_grid) <= (520224 >> L)
        e_b7 = float(np.abs(H_bin7[leg] - H_c_ex[leg]).max())
        test_H(f"EXACT_sq + binom7(err={e_b7:.2f}H)", db, L, fT, np.rint(H_sq_ex + H_bin7).astype(np.int64), ref_arr, tol)

        # 8-octant exact linear interpolation (m4..m9!)
        z1 = Z[1]; sgn_z = 1 - 2 * z1
        m_bits = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 11)]
        oc = 4 * m_bits[1] + 2 * m_bits[2] + m_bits[3]
        # Exact continuous linear fit per octant on x = |p|/(1/128)
        x_abs = np.abs(pf) * 128.0
        c_oct = np.zeros_like(H_c_ex)
        for o in range(8):
            x0, x1 = o / 8.0, (o + 1) / 8.0
            y0, y1 = 80.0 * x0**3, 80.0 * x1**3
            slope = (y1 - y0) / (x1 - x0)
            # Center linear approximation by subtracting half of max sagitta
            mid_x = 0.5 * (x0 + x1)
            sag = 0.5 * (y0 + y1) - 80.0 * mid_x**3
            pred = y0 + slope * (x_abs - x0) - 0.5 * sag
            c_oct = np.where(oc == o, pred, c_oct)
        H_oct_c = sgn_z * c_oct + (m_bits[1] & m_bits[2] & m_bits[3])
        e_oct = float(np.abs(H_oct_c[leg] - H_c_ex[leg]).max())
        test_H(f"EXACT_sq + oct8_cont(err={e_oct:.2f}H)", db, L, fT, np.rint(H_sq_ex + H_oct_c).astype(np.int64), ref_arr, tol)

        # Combo: H_sq(ij<=16) + oct8_cont, H_sq(ij<=17) + oct8_cont
        for mij in (16, 17):
            hsq, e_sq = build_H_sq_trunc(Z, L, mij)
            H_tab = np.rint(hsq + H_oct_c).astype(np.int64)
            e_tot = float(np.abs(H_tab[leg] - H_ex[leg]).max())
            test_H(f"H_sq(ij<={mij}) + oct8_cont(tot={e_tot:.2f}H)", db, L, fT, H_tab, ref_arr, tol)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
