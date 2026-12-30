# SPDX-License-Identifier: Apache-2.0
"""Test our BRAND-NEW Bitwise Zero-Carry 4-Quarter Cubic (zc4q) family!
Every bit b[5..0] is computed directly with ZERO internal carry chain and ZERO cap circuit!
Test on BOTH p0_base (Track 0) and j6_1 (Track 1) for L=6 and L=7!"""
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

def eval_zc4q(Z, variant):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5; p345 = p34 & m5
    W = 16*m3 + 8*m4 + 4*m5 + 2*m6 + m7

    if variant == "zc4q_raw":
        # Pure zero-carry: q1=4m3+2m4+m5, q2=8+(W>>1), q3=28+W  (15 ANDs total for ALL 6 bits! 12 ANDs if b0=0!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + m5,
              np.where(q == 2, 8 + (W >> 1),
                               28 + W)))
        return sgn * mag

    if variant == "zc4q_fix2":
        # Add +2*(m3&m4) on q=2 (ONLY flips b3,b2 on p345 and b1 on p34!) + +1*(~m3) on q=1!
        # Check q=1: 4*m3 + 2*m4 + m5 + (~m3 & ~m5) -> sets b0 = ~m3 | m5 (ZERO carry!)
        # Check q=2: 8 + (W>>1) + 2*p34 (range 8..25!)
        # Check q=3: 28 + W (range 28..59!) -> or 28 + W + p345? At 11111: 59+1=60 (NO CARRY if only on ~m7? Wait m7=1: 59+1=60!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + (m5 | (1 - m3)),
              np.where(q == 2, 8 + (W >> 1) + 2*p34,
                               28 + W)))
        return sgn * mag

    if variant == "zc4q_fix23":
        # Same + +2*p34 on q=3? Wait at m3=m4=m5=1: 28+16+8+4 = 56 -> +2 gives 58..61 -> cap 60!
        # Better: +2*(p34 & ~m5) + 1*(p34 & m5) on q=3 -> at 110: 54..57, at 111: 57..60!! AUTO-CAPPED <= 60!!
        # Wait: even cleaner ZERO-CARRY on q=3 at 110 (52..55 -> 54..57) and 111 (56..59 -> 58..61)?
        # Check 28 + W + (p34 & ~m5)*2 + (p34 & m5 & ~m6)*2 -> ZERO carry into bit 3!
        # Let's check exact accuracy of +2*p34 on q=2 AND +2*(p34 & ~m5) + (p34 & m5) on q=3 (max 60!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + (m5 | (1 - m3)),
              np.where(q == 2, 8 + (W >> 1) + 2*p34,
                               28 + W + 2*(p34 & (1 - m5)) + (p34 & m5))))
        return sgn * mag

    if variant == "zc4q_best":
        # Ultra-accurate zero-carry + tiny p34/p35 tweaks (max 60 AUTO-CAPPED!):
        # q=1: 1 + 3*m3 + m4 + m5 + p34  (1..7)
        # q=2: 8 + (W>>1) + 2*p34 + p35  (8..26)
        # q=3: 27 + W + 2*p34 + p35  (at 11111: 27+31+3 = 61 -> drop m7 at q3&p345 -> 60!)
        # Actually compare pure 28 + W + (m3 & m4) (adds +1 on m3=m4=1 -> 53..60, ZERO CAP!):
        # Wait: at q=3, 28 + W has err +1 at w=0, +1 at w=0.5, -0.7 at w=0.75, -1 at w=1!
        # Subtracting 1 when ~m3 (27 + W on m3=0: 27..42, 28 + W + 2*p34 on m3=1?):
        # Look! At m3=0: 27..42! At m3=1, m4=0: 44..51 (exact 43..52.7)! At m3=1, m4=1: 54..60 (exact 52.7..60)!
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + (m5 | (1 - m3)),
              np.where(q == 2, 8 + (W >> 1) + 2*p34 + p35,
                               27 + W + m3 + 2*(p34 & (1 - m5)) + (p34 & m5))))
        return sgn * mag

    if variant == "zc4q_even":
        # PURE EVEN-IN-U (ZERO b0!! ONLY 5 BITS b[5..1]!! ONLY 12 ANDs TOTAL FOR ALL 5 BITS!!)
        # q=0: 0
        # q=1: 4*m3 + 2*m4                (0, 2, 4, 6)
        # q=2: 8 + 8*m3 + 4*m4 + 2*m5     (8..22) + 2*p34 -> (8..24)!
        # q=3: 28 + 16*m3 + 8*m4 + 4*m5 + 2*m6 (28..58) + 2*p34 -> (28..60 AUTO-CAPPED!!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4,
              np.where(q == 2, 8 + 8*m3 + 4*m4 + 2*m5 + 2*p34,
                               28 + 16*m3 + 8*m4 + 4*m5 + 2*m6 + 2*p34)))
        return sgn * mag

    if variant == "zc4q_even_raw":
        # ZERO p34!! ONLY 11 ANDs TOTAL FOR ALL 5 BITS (b5..b1)!! EVEN IN U!! AUTO-CAPPED <= 58!!
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4,
              np.where(q == 2, 8 + 8*m3 + 4*m4 + 2*m5,
                               28 + 16*m3 + 8*m4 + 4*m5 + 2*m6)))
        return sgn * mag

    raise ValueError(variant)

def main():
    t0 = time.perf_counter()
    # 1. Print pure cubic error stats!
    t_g = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
    leg = (t_g >= -8129) & (t_g <= 8128)
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
    Zg = z_bits(t_g, 14)
    print("=== ZERO-CARRY BITWISE 4Q CUBIC ACCURACY (legal |T| <= 8128) ===")
    for v in ["zc4q_raw", "zc4q_fix2", "zc4q_fix23", "zc4q_best", "zc4q_even", "zc4q_even_raw"]:
        c = eval_zc4q(Zg, v)
        e = c[leg] - c34_ex[leg]
        print(f"  {v:16s} | max={int(c[leg].max()):2d} | err=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

    # 2. Screen on 104k hard probe for p0_base AND j6_1!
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

    for fmode, db in [("p0_base", p0), ("j6_1", p_j61)]:
        p = db["p"][idx].astype(np.int64)
        print(f"\n=== ZC4Q PROBE ON [{fmode}] ===")
        tests = [
            ("L6_h6_zc4q_raw",       6, 6, "zc4q_raw"),
            ("L6_h6_zc4q_fix2",      6, 6, "zc4q_fix2"),
            ("L6_h5_zc4q_fix2",      6, 5, "zc4q_fix2"),
            ("L6_h6_zc4q_fix23",     6, 6, "zc4q_fix23"),
            ("L6_h5_zc4q_fix23",     6, 5, "zc4q_fix23"),
            ("L6_h3_zc4q_fix23",     6, 3, "zc4q_fix23"),
            ("L6_h6_zc4q_best",      6, 6, "zc4q_best"),
            ("L6_h5_zc4q_best",      6, 5, "zc4q_best"),
            ("L6_h3_zc4q_best",      6, 3, "zc4q_best"),
            ("L6_h6_zc4q_even",      6, 6, "zc4q_even"),
            ("L6_h5_zc4q_even",      6, 5, "zc4q_even"),
            ("L6_h3_zc4q_even",      6, 3, "zc4q_even"),
            ("L6_h5_zc4q_even_raw",  6, 5, "zc4q_even_raw"),
            ("L7_h5_zc4q_fix23",     7, 5, "zc4q_fix23"),
            ("L7_h3_zc4q_fix23",     7, 3, "zc4q_fix23"),
            ("L7_h5_zc4q_best",      7, 5, "zc4q_best"),
            ("L7_h3_zc4q_best",      7, 3, "zc4q_best"),
            ("L7_h5_zc4q_even",      7, 5, "zc4q_even"),
        ]
        ub_grid = [0, 1] if fmode == "p0_base" else [-1, 0, 1]
        csq = {}
        for nm, L, nh_k, v in tests:
            B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
            tg = np.arange(-half_n, half_n, dtype=np.int64)
            if (L, nh_k) not in csq:
                Z = z_bits(tg, B)
                sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
                csq[(L, nh_k)] = (Z, sq)
            Z, sq = csq[(L, nh_k)]
            c3 = eval_zc4q(Z, v)
            best = (-1e30, None)
            for ub in ub_grid:
                fe = ((sq + c3 + ub) & ~1)[(p >> L) + half_n]
                mf, mr, mi = eval_relaxed_lp_clean(q_p, k_p, p, fe, ref_p, tol_p, BASE_CFG["delta"])
                if mr > best[0]: best = (mr, (ub, mf, mr, mi))
            ub, mf, mr, mi = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"  {nm:26s} | ub={ub:+d} | M_fix={mf:12.0f} | M_rel={mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)
    print(f"Done in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
