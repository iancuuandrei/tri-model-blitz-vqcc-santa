# SPDX-License-Identifier: Apache-2.0
"""Fast probe screen for FIVE optimization on BOTH p0.npy (Track 0) and j6_1 (Track 1).
Tests partial-h (nh=6,5,4,3,0), L=6 and L=7, and all zero-LUT algebraic cubics:
  binom7_cap60, c_clean, 4q_2and, 4q_2and_q4, 4q_1and, 4q_lin,
  4qP_2and_nocap, 4qP_2and_v2, 4qP_1and_nocap, 4qP_lin_nocap,
  MILP-optimal 4qP_2and_milp30 / 4qP_1and_milp30 / 4qP_lin_milp30, and Walsh cubics."""
import os, sys, json, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import linprog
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

from short_parity import objective, N, S, apply
from screen_v2 import z_bits
import explore_short as E
import test_centered as T
from verify_a1_pass import binom_cubic_a1_m6_7bit
from verify_full_domain_taps import load_front_db, eval_cubic_unclamped, SPECS, SN0, BASE_CFG
from explore_sweet_spots import folded_square_partial_h, eval_new_cubic

def eval_relaxed_lp_clean(q, k, p, f_even, ref, tol, base_delta):
    u0 = np.clip(2 * p + (f_even & ~1), -(1 << 20), (1 << 20) - 2)
    u1 = u0 | 1
    y0, _ = E.main_m(q, u0, 6); w0 = T.obs_standard(y0, k)
    y1, _ = E.main_m(q, u1, 6); w1 = T.obs_standard(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    bits = np.arange(33, dtype=np.int64)

    def run_lp_pair(allow_choice):
        dd = np.asarray(base_delta, dtype=np.int64)
        z_last = 1e30
        for it in range(20):
            v0 = e0 + apply(w0, dd); v1 = e1 + apply(w1, dd)
            if allow_choice:
                y_lo = v1 < v0; y_hi = v1 > v0
                ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
            else:
                y_lo = np.zeros(len(tol), dtype=bool); y_hi = y_lo
                ui = tol - np.abs(v0)
            if it == 0:
                ix = np.argpartition(ui, min(len(tol) - 1, 500))[:500]
            else:
                if int(ui.min()) >= z_last - 40:
                    break
                ix = np.union1d(ix, np.argpartition(ui, min(len(tol) - 1, 250))[:250])
            wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
            A = ((wa[:, None] >> bits) & 1).astype(np.float64)
            A[len(ix):] *= -1.0
            A_ub = np.column_stack([A, np.ones(len(A))])
            b_ub = np.r_[
                (tol[ix] - np.where(y_lo[ix], e1[ix], e0[ix])) / S,
                (tol[ix] + np.where(y_hi[ix], e1[ix], e0[ix])) / S,
            ]
            res = linprog([0] * 33 + [-1], A_ub=A_ub, b_ub=b_ub, bounds=(None, None))
            if not res.success:
                return -1e18, (999999, 999999), None
            z = res.x * S
            z_last = float(z[-1])
            if z_last < -2e7:
                return z_last, (999999, 999999), None
            dd = np.rint(z[:-1]).astype(np.int64)
        s0 = tol - np.abs(e0 + apply(w0, dd))
        s1 = tol - np.abs(e1 + apply(w1, dd))
        if allow_choice:
            best_s = np.maximum(s0, s1)
            m = int(best_s.min())
            return m, (int(np.sum(np.minimum(s0, s1) < m)), int(np.sum(np.minimum(s0, s1) < 0))), dd
        return int(s0.min()), (0, 0), dd

    m_fix, _, _ = run_lp_pair(False)
    m_rel, mand_info, _ = run_lp_pair(True)
    return m_fix, m_rel, mand_info

def eval_c_clean(Z):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    H3 = 4 * m[1] + 2 * m[2] + m[3]
    R4 = 8 * m[4] + 4 * m[5] + 2 * m[6] + m[7]
    base_H = np.array([0, 0, 1, 3, 8, 16, 27, 43], dtype=np.int64)
    k3 = m[1] & m[2]; k2 = m[1] & (1 - m[2]); k1 = m[3] & (m[1] | m[2])
    q2 = (R4 + 3) >> 2
    mag = base_H[H3] + k3 * R4 + k2 * (R4 >> 1) + k1 * q2 + (H3 == 2).astype(np.int64) * (q2 >> 1) + (H3 == 1).astype(np.int64) * (R4 >= 10).astype(np.int64)
    c4 = (H3 == 7).astype(np.int64)
    return np.minimum(sgn * mag + c4, 60)

def eval_milp_cubics(Z, cname):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5
    if cname == "4qP_2and_milp30":
        # ws=[[0,2,1,1,0,0,0], [4,4,2,1,1,1,0], [14,8,3,2,1,2,0]] -> actually ONLY 1 AND (p34)!!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2*m3 + m4 + m5,
               np.where(q == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                                14 + 8*m3 + 3*m4 + 2*m5 + m6 + 2*p34)))
        return 2 * sgn * magP
    if cname == "4qP_1and_milp30":
        # ws=[[0,2,1,1,0,0], [4,4,2,1,1,1], [13,9,4,2,1,1]] -> ONLY 1 AND (p34)!!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2*m3 + m4 + m5,
               np.where(q == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                                13 + 9*m3 + 4*m4 + 2*m5 + m6 + p34)))
        return 2 * sgn * magP
    if cname == "4qP_lin_milp30":
        # ZERO inner ANDs!!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2*m3 + m4 + m5,
               np.where(q == 2, 3 + 5*m3 + 2*m4 + 2*m5 + m6,
                                13 + 9*m3 + 5*m4 + 2*m5 + m6)))
        return 2 * sgn * magP
    if cname == "walshP_s10_c30":
        z = Z
        gP = (30 - 16*z[1] - 14*z[2] - 8*z[3] - 4*z[4] - 2*z[5] - z[6]
              - 6*(z[1]^z[2]^z[3]) - 3*(z[1]^z[2]^z[4])
              - (z[1]^z[2]^z[5]) - (z[1]^z[2]^z[6]) - (z[1]^z[3]^z[4])
              - (z[1]^z[4]^z[5]) - (z[2]^z[3]^z[4]) - (z[2]^z[3]^z[5]))
        return 2 * gP
    if cname == "4q_2and_c58":
        # From clean_cubics_meta.json (ZERO CAP!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 8 + 8*m3 + 4*m4 + 2*m5 + m6 + 2*p34 + p35,
                               26 + 19*m3 + 12*m4 + 4*m5 - 3*p34)))
        return sgn * mag
    if cname == "4q_1and_c58":
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 7 + 9*m3 + 4*m4 + 3*m5 + m6 + m7 + p34,
                               28 + 19*m3 + 9*m4 + m5 + m6)))
        return sgn * mag
    if cname == "4q_lin_c58":
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4*m3 + 2*m4 + m5 + m6,
              np.where(q == 2, 7 + 10*m3 + 5*m4 + 2*m5 + m6 + m7,
                               28 + 19*m3 + 9*m4 + m5 + m6)))
        return sgn * mag
    raise ValueError(cname)

def main():
    t0 = time.perf_counter()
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

    def get_cubic(Z, t_grid, L, cname):
        if cname == "binom7_cap60":
            t6 = t_grid if L == 6 else np.clip(t_grid * 2, -8192, 8191)
            return np.minimum(binom_cubic_a1_m6_7bit(t6, 6), 60)
        if cname == "c_clean":
            return eval_c_clean(Z)
        if cname in ("4q_2and", "4q_2and_q4", "4q_1and", "4q_lin", "walsh_milp_s10"):
            return eval_cubic_unclamped(Z, cname)
        if cname in ("4qP_2and_nocap", "4qP_2and_v2", "4qP_1and_nocap", "4qP_lin_nocap", "4q_2and_centered"):
            return eval_new_cubic(Z, cname)
        return eval_milp_cubics(Z, cname)

    for fmode, db in [("p0_base", p0), ("j6_1", p_j61)]:
        p = db["p"][idx].astype(np.int64)
        print("\n" + "=" * 125)
        print(f"=== HARD 104k PROBE SCREEN ON [{fmode}] ===")
        print(f"{'Candidate':36s} | ub | cap | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
        print("-" * 125)

        tests = [
            # L=6: nh=6 vs nh=5 vs nh=4 vs nh=3!
            ("L6_h6_binom7_cap60",      6, 6, 7, "binom7_cap60"),
            ("L6_h5_binom7_cap60",      6, 5, 7, "binom7_cap60"),
            ("L6_h4_binom7_cap60",      6, 4, 7, "binom7_cap60"),
            ("L6_h3_binom7_cap60",      6, 3, 7, "binom7_cap60"),
            ("L6_h6_c_clean",           6, 6, 7, "c_clean"),
            ("L6_h5_c_clean",           6, 5, 7, "c_clean"),
            ("L6_h6_4q_2and",           6, 6, 7, "4q_2and"),
            ("L6_h6_4q_2and_q4",        6, 6, 7, "4q_2and_q4"),
            ("L6_h5_4q_2and",           6, 5, 7, "4q_2and"),
            ("L6_h5_4q_2and_q4",        6, 5, 7, "4q_2and_q4"),
            ("L6_h3_4q_2and_q4",        6, 3, 7, "4q_2and_q4"),
            ("L6_h6_4q_2and_c58",       6, 6, 7, "4q_2and_c58"),
            ("L6_h6_4q_1and",           6, 6, 7, "4q_1and"),
            ("L6_h5_4q_1and",           6, 5, 7, "4q_1and"),
            ("L6_h6_4q_lin",            6, 6, 7, "4q_lin"),
            ("L6_h5_4q_lin",            6, 5, 7, "4q_lin"),
            ("L6_h6_4qP_2and_nocap",    6, 6, 7, "4qP_2and_nocap"),
            ("L6_h5_4qP_2and_nocap",    6, 5, 7, "4qP_2and_nocap"),
            ("L6_h6_4qP_2and_v2",       6, 6, 7, "4qP_2and_v2"),
            ("L6_h5_4qP_2and_v2",       6, 5, 7, "4qP_2and_v2"),
            ("L6_h6_4qP_2and_milp30",   6, 6, 7, "4qP_2and_milp30"),
            ("L6_h5_4qP_2and_milp30",   6, 5, 7, "4qP_2and_milp30"),
            ("L6_h6_4qP_1and_milp30",   6, 6, 7, "4qP_1and_milp30"),
            ("L6_h5_4qP_1and_milp30",   6, 5, 7, "4qP_1and_milp30"),
            ("L6_h6_4qP_lin_milp30",    6, 6, 7, "4qP_lin_milp30"),
            ("L6_h5_4qP_lin_milp30",    6, 5, 7, "4qP_lin_milp30"),
            ("L6_h6_walsh_milp_s10",    6, 6, 7, "walsh_milp_s10"),
            ("L6_h5_walsh_milp_s10",    6, 5, 7, "walsh_milp_s10"),
            ("L6_h6_walshP_s10_c30",    6, 6, 7, "walshP_s10_c30"),
            ("L6_h5_walshP_s10_c30",    6, 5, 7, "walshP_s10_c30"),
            # L=7 (B=13, max nh = 5!)
            ("L7_h5_binom7_cap60",      7, 5, 7, "binom7_cap60"),
            ("L7_h5_4q_2and",           7, 5, 7, "4q_2and"),
            ("L7_h5_4q_2and_q4",        7, 5, 7, "4q_2and_q4"),
            ("L7_h5_4q_1and",           7, 5, 7, "4q_1and"),
            ("L7_h5_4q_lin",            7, 5, 7, "4q_lin"),
            ("L7_h5_4qP_2and_nocap",    7, 5, 7, "4qP_2and_nocap"),
            ("L7_h5_4qP_2and_v2",       7, 5, 7, "4qP_2and_v2"),
            ("L7_h5_4qP_2and_milp30",   7, 5, 7, "4qP_2and_milp30"),
            ("L7_h5_4qP_1and_milp30",   7, 5, 7, "4qP_1and_milp30"),
            ("L7_h5_4qP_lin_milp30",    7, 5, 7, "4qP_lin_milp30"),
            ("L7_h3_4q_2and_q4",        7, 3, 7, "4q_2and_q4"),
            ("L7_h3_4qP_1and_milp30",   7, 3, 7, "4qP_1and_milp30"),
        ]
        ub_grid = [0, 1, 2] if fmode == "p0_base" else [-1, 0, 1]
        cache_sq = {}
        for nm, L, nh_k, mi, cname in tests:
            B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
            t_grid = np.arange(-half_n, half_n, dtype=np.int64)
            key_sq = (L, nh_k, mi)
            if key_sq not in cache_sq:
                Z = z_bits(t_grid, B)
                sq, ni, nh, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=mi)
                cache_sq[key_sq] = (Z, sq)
            Z, sq = cache_sq[key_sq]
            c3_raw = get_cubic(Z, t_grid, L, cname)
            t_top = 520223 >> L
            sq_top = int(sq[t_top + half_n])
            best = (-1e30, None)
            for ub in ub_grid:
                cap = min(60, 8129 - sq_top - ub)
                f_even = (sq + np.minimum(c3_raw, cap) + ub) & ~1
                fe_p = f_even[(p >> L) + half_n]
                mf, mr, mi_t = eval_relaxed_lp_clean(q_p, k_p, p, fe_p, ref_p, tol_p, BASE_CFG["delta"])
                if mr > best[0]:
                    best = (mr, (ub, cap, mf, mr, mi_t))
            ub, cap, mf, mr, mi_t = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{nm:36s} | {ub:+2d} | {cap:3d} | {mf:12.0f} | {mr:12.0f} | {mi_t[0]:4d}/{mi_t[1]:<5d} | {ph}", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
