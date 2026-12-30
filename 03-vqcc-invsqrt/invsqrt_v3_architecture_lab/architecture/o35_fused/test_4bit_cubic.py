# SPDX-License-Identifier: Apache-2.0
"""Test ultra-low-AND (6-9 TOTAL ANDs!) 4-bit (step-4 in U = step-2 in H!) AND 5-bit cubics on j6_1 and p0_base!"""
import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

from short_parity import objective, N
from screen_v2 import z_bits
from verify_full_domain_taps import load_front_db, SN0, BASE_CFG
from explore_sweet_spots import folded_square_partial_h
from screen_joint_candidates import eval_relaxed_lp_clean

def eval_tiny4(Z, variant):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6 = m[1], m[2], m[3], m[4], m[5], m[6]
    q = 2 * m1 + m2
    p34 = m3 & m4

    if variant == "c4_6and":
        # 6 ANDs total: q0=0, q1=m3, q2=2+2m3+m4, q3=8+4m3+2m4+m5  (x4 in U -> 0..60)
        m4_v = np.where(q == 0, 0, np.where(q == 1, m3, np.where(q == 2, 2 + 2*m3 + m4, 8 + 4*m3 + 2*m4 + m5)))
        return 4 * sgn * m4_v

    if variant == "c4_7and_fix":
        # Fix q3(m3=m4=0): 8->7, q2(m3=m4=1): +1 -> max err +-2 ULP!
        m4_v = np.where(q == 0, 0,
               np.where(q == 1, m3,
               np.where(q == 2, 2 + 2*m3 + m4 + p34,
                                7 + 4*m3 + 2*m4 + m5 + p34)))
        return 4 * sgn * m4_v

    if variant == "c4_exact_round":
        # Exact round(16 * u^3), cap 15 (upper bound for ANY 4-bit cubic!)
        idx5 = 16*m1 + 8*m2 + 4*m3 + 2*m4 + m5
        u5 = (idx5 + 0.5) / 32.0
        m4_v = np.minimum(np.rint(16.0 * (u5 ** 3)).astype(np.int64), 15)
        return 4 * sgn * m4_v

    if variant == "c5_exact_round":
        # Exact round(32 * u^3), cap 30 (upper bound for ANY 5-bit even-in-U cubic!)
        idx6 = 32*m1 + 16*m2 + 8*m3 + 4*m4 + 2*m5 + m6
        u6 = (idx6 + 0.5) / 64.0
        m5_v = np.minimum(np.rint(32.0 * (u6 ** 3)).astype(np.int64), 30)
        return 2 * sgn * m5_v

    if variant == "c5_8and":
        # 5-bit (even in U, 0..60): q1=2m3+m4, q2=4+4m3+2m4+m5+p34, q3=15+8m3+4m4+2m5+m6 (15..30 -> 30..60, wait at 0000: 15->14)
        # Wait: 16 + 8m3 + 4m4 + 2m5 + m6 is 16..31! Subtract 2 on (~m3 & ~m4) -> 14..30!
        # Check: at q3, [1, m3, m4, m5, m6] = 16..31; cap 31->30, fix 00xx: 14..17!
        m5_v = np.where(q == 0, 0,
               np.where(q == 1, 2*m3 + m4,
               np.where(q == 2, 4 + 4*m3 + 2*m4 + m5 + p34,
                                14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34)))
        return 2 * sgn * m5_v

    raise ValueError(variant)

def main():
    t0 = time.perf_counter()
    t_g = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
    leg = (t_g >= -8129) & (t_g <= 8128)
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
    Zg = z_bits(t_g, 14)
    for v in ["c4_6and", "c4_7and_fix", "c4_exact_round", "c5_exact_round", "c5_8and"]:
        c = eval_tiny4(Zg, v)
        e = c[leg] - c34_ex[leg]
        print(f"  {v:16s} | max={int(c[leg].max()):2d} | err=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    p0 = load_front_db("p0_base"); p_j61 = load_front_db("j6_1")
    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = SN0[i]
    c_all = (2 * q_all + 1) * 8.0; t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
    dp2_all = 2.0 * (p_all - (1 << 26) * t_all)
    idx = np.unique(np.concatenate([
        np.arange(0, 2048, dtype=np.int64),
        np.argpartition(dp2_all, 15000)[:15000],
        np.argpartition(-dp2_all, 15000)[:15000],
        np.argpartition(-np.abs(p_all), 15000)[:15000],
        np.arange(0, N, 53, dtype=np.int64),
    ]))
    q_p = q_all[idx]; k_p = k_all[idx]; ref_p = ref["ref"][idx]; tol_p = ref["tol"][idx]

    p = p_j61["p"][idx].astype(np.int64)
    print("\n=== 4-BIT & 5-BIT CUBIC PROBE ON [j6_1] ===")
    tests = [
        ("L6_h6_c4_6and",       6, 6, "c4_6and"),
        ("L6_h6_c4_7and_fix",   6, 6, "c4_7and_fix"),
        ("L6_h5_c4_7and_fix",   6, 5, "c4_7and_fix"),
        ("L6_h3_c4_7and_fix",   6, 3, "c4_7and_fix"),
        ("L6_h6_c4_exact",      6, 6, "c4_exact_round"),
        ("L6_h5_c4_exact",      6, 5, "c4_exact_round"),
        ("L6_h3_c4_exact",      6, 3, "c4_exact_round"),
        ("L6_h6_c5_exact",      6, 6, "c5_exact_round"),
        ("L6_h5_c5_exact",      6, 5, "c5_exact_round"),
        ("L6_h3_c5_exact",      6, 3, "c5_exact_round"),
        ("L7_h5_c4_7and_fix",   7, 5, "c4_7and_fix"),
        ("L7_h5_c4_exact",      7, 5, "c4_exact_round"),
        ("L7_h5_c5_exact",      7, 5, "c5_exact_round"),
        ("L7_h3_c5_exact",      7, 3, "c5_exact_round"),
    ]
    csq = {}
    for nm, L, nh_k, v in tests:
        B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
        tg = np.arange(-half_n, half_n, dtype=np.int64)
        if (L, nh_k) not in csq:
            Z = z_bits(tg, B)
            sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
            csq[(L, nh_k)] = (Z, sq)
        Z, sq = csq[(L, nh_k)]
        c3 = eval_tiny4(Z, v)
        best = (-1e30, None)
        for ub in (-1, 0, 1):
            fe = ((sq + c3 + ub) & ~1)[(p >> L) + half_n]
            mf, mr, mi = eval_relaxed_lp_clean(q_p, k_p, p, fe, ref_p, tol_p, BASE_CFG["delta"])
            if mr > best[0]: best = (mr, (ub, mf, mr, mi))
        ub, mf, mr, mi = best[1]
        ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
        print(f"  {nm:24s} | ub={ub:+d} | M_fix={mf:12.0f} | M_rel={mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)
    print(f"Done in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
