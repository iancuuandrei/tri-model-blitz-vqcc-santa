# SPDX-License-Identifier: Apache-2.0
"""Screen our ultra-clean ZERO-CAP cubics (4q_2and_m6_nocap, 4q_1and_m6_nocap, flat6b/7/8_nocap60)
on BOTH p0_base (Track 0) and j6_1 (Track 1), for L=6 (nh=6,5,3) and L=7 (nh=5,3)!"""
import os, sys, json, time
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

def eval_nocap(Z, cname, flat_meta):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5
    W4 = 8 * m3 + 4 * m4 + 2 * m5 + m6
    if cname == "4q_2and_m6_nocap":
        # AUTO-CAPPED <= 60!! Only 6 bits m1..m6!
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 8 + W4 + 2*p34 + p35,
                               27 + 2*W4 + 2*p34 + p35)))
        return sgn * mag
    if cname == "4q_2and_m6_q4_nc":
        # AUTO-CAPPED <= 60 (quartic +1 on q==3 & m3 & (~m6), or +1 on q==3 & m3 & ~m5):
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 8 + W4 + 2*p34 + p35,
                               27 + 2*W4 + 2*p34 + p35)))
        c4 = ((q == 3) & (m3 == 1) & (m6 == 0)).astype(np.int64)
        return sgn * mag + c4
    if cname == "4q_1and_m6_nocap":
        # ONLY 1 INNER AND (p34), AUTO-CAPPED <= 60!! Only 6 bits m1..m6!
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 7 + W4 + m3 + m5 + p34,
                               27 + 2*W4 + m5 + 2*p34)))
        return sgn * mag
    if cname == "4q_lin_m6_nocap":
        # ZERO INNER ANDs!! AUTO-CAPPED <= 60!! Only 6 bits m1..m6!
        # q=3 max: 26 + 18 + 8 + 4 + 2 + 2? Wait: 26 + 19*m3 + 9*m4 + 4*m5 + 2*m6 = 60!!
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + m5 + m6,
              np.where(q == 2, 7 + 10*m3 + 5*m4 + 2*m5 + m6,
                               26 + 19*m3 + 9*m4 + 4*m5 + 2*m6)))
        return sgn * mag
    if cname in flat_meta:
        info = flat_meta[cname]
        w = info["w"]
        pmap = {
            "p12": m1 & m2, "p13": m1 & m3, "p14": m1 & m4, "p15": m1 & m5, "p16": m1 & m6,
            "p23": m2 & m3, "p24": m2 & m4,
            "p123": m1 & m2 & m3, "p124": m1 & m2 & m4, "p125": m1 & m2 & m5,
        }
        cols = [np.ones_like(m1)] + [m[i] for i in range(1, info["lins"] + 1)] + [pmap[pn] for pn in info["pnames"]]
        mag = sum(int(wi) * ci for wi, ci in zip(w, cols))
        return sgn * mag
    raise ValueError(cname)

def main():
    t0 = time.perf_counter()
    flat_meta = json.loads((HERE / "_flat_cubics_tmp.json").read_text())
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    p0 = load_front_db("p0_base")
    p_j61 = load_front_db("j6_1")

    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = SN0[i]
    c_all = (2 * q_all + 1) * 8.0
    t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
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
        print("\n" + "=" * 115)
        print(f"=== ZERO-CAP CUBICS PROBE ON [{fmode}] ===")
        print(f"{'Candidate':32s} | ub | max_c | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
        print("-" * 115)
        tests = [
            ("L6_h6_4q_2and_m6_nocap",   6, 6, "4q_2and_m6_nocap"),
            ("L6_h5_4q_2and_m6_nocap",   6, 5, "4q_2and_m6_nocap"),
            ("L6_h6_4q_2and_m6_q4_nc",   6, 6, "4q_2and_m6_q4_nc"),
            ("L6_h5_4q_2and_m6_q4_nc",   6, 5, "4q_2and_m6_q4_nc"),
            ("L6_h3_4q_2and_m6_nocap",   6, 3, "4q_2and_m6_nocap"),
            ("L6_h6_4q_1and_m6_nocap",   6, 6, "4q_1and_m6_nocap"),
            ("L6_h5_4q_1and_m6_nocap",   6, 5, "4q_1and_m6_nocap"),
            ("L6_h3_4q_1and_m6_nocap",   6, 3, "4q_1and_m6_nocap"),
            ("L6_h6_4q_lin_m6_nocap",    6, 6, "4q_lin_m6_nocap"),
            ("L6_h5_4q_lin_m6_nocap",    6, 5, "4q_lin_m6_nocap"),
            ("L6_h6_flat6b_nocap60",     6, 6, "flat6b_nocap60"),
            ("L6_h6_flat7_nocap60",      6, 6, "flat7_nocap60"),
            ("L6_h5_flat7_nocap60",      6, 5, "flat7_nocap60"),
            ("L6_h3_flat7_nocap60",      6, 3, "flat7_nocap60"),
            ("L7_h5_4q_2and_m6_nocap",   7, 5, "4q_2and_m6_nocap"),
            ("L7_h3_4q_2and_m6_nocap",   7, 3, "4q_2and_m6_nocap"),
            ("L7_h5_4q_1and_m6_nocap",   7, 5, "4q_1and_m6_nocap"),
            ("L7_h3_4q_1and_m6_nocap",   7, 3, "4q_1and_m6_nocap"),
            ("L7_h5_4q_lin_m6_nocap",    7, 5, "4q_lin_m6_nocap"),
            ("L7_h5_flat7_nocap60",      7, 5, "flat7_nocap60"),
            ("L7_h3_flat7_nocap60",      7, 3, "flat7_nocap60"),
        ]
        ub_grid = [0, 1] if fmode == "p0_base" else [-1, 0, 1]
        cache_sq = {}
        for nm, L, nh_k, cname in tests:
            B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
            t_grid = np.arange(-half_n, half_n, dtype=np.int64)
            if (L, nh_k) not in cache_sq:
                Z = z_bits(t_grid, B)
                sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
                cache_sq[(L, nh_k)] = (Z, sq)
            Z, sq = cache_sq[(L, nh_k)]
            c3 = eval_nocap(Z, cname, flat_meta)
            max_c = int(c3.max())
            best = (-1e30, None)
            for ub in ub_grid:
                f_even = (sq + c3 + ub) & ~1
                fe_p = f_even[(p >> L) + half_n]
                mf, mr, mi_t = eval_relaxed_lp_clean(q_p, k_p, p, fe_p, ref_p, tol_p, BASE_CFG["delta"])
                if mr > best[0]:
                    best = (mr, (ub, mf, mr, mi_t))
            ub, mf, mr, mi_t = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{nm:32s} | {ub:+2d} | {max_c:5d} | {mf:12.0f} | {mr:12.0f} | {mi_t[0]:4d}/{mi_t[1]:<5d} | {ph}", flush=True)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
