# SPDX-License-Identifier: Apache-2.0
"""Inspect exact truth-table & algebraic AND-count of LIFT.populate and RECOVER on L=5 vs L=6!"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import norm_root_m7_full, div2_m7_from_D19, MAX_X
from screen_sandwich_3m import div1_f5_dm1


def anf_summary(name, tt, nbits, vnames):
    N = 1 << nbits
    anf = np.asarray(tt, dtype=np.int64).copy()
    for i in range(nbits):
        for m in range(N):
            if (m >> i) & 1:
                anf[m] ^= anf[m ^ (1 << i)]
    deg = max((m.bit_count() for m in range(N) if anf[m]), default=0)
    nt = int(np.sum(anf != 0))
    print(f"    {name:14s}: deg={deg}, n_terms={nt:2d}")


def main():
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P_uniq = np.unique(P)

    for L in (6, 5):
        B = 19 - L; half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        q16 = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= 15:
                    q16 += 3 * (1 << (15 - s)) * (1 - (zb(i) ^ zb(j)))
        q16 -= q16[half]
        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
        m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
        hP = (q16 + sgn * m5_ex * 8 + 4) >> 4

        T_old = P_uniq >> L; L_in = P_uniq & ((1 << L) - 1)
        A_sum = L_in + hP[T_old + half]
        L_out = A_sum & ((1 << L) - 1); C_val = A_sum >> L
        T_new = T_old + C_val
        mag_o = np.where(T_old < 0, ~T_old, T_old)
        mag_n = np.where(T_new < 0, ~T_new, T_new)
        s_bit = (T_new < 0).astype(np.int64)
        c_lo = C_val & 3

        # 1. POPULATE: notice C = ((L_in + hP) >> L) ~ 24 * (b/32)^2 (L=6) or 48 * (b/64)^2 (L=5)!
        # Check exact polynomial / quadratic formula for C_est(b) so that:
        #   `h = (C_est(b) + [c_lo < thresh(b)]) >> 2` OR directly `C_approx(b) = (3 * b^2) >> shift`!!
        kb = 5 if L == 6 else 6
        sh = (B - 1) - kb
        bo = mag_o >> sh; bn = mag_n >> sh
        nb = 1 << kb
        cmin = np.full(nb, 999, dtype=np.int64)
        cmax = np.full(nb, -1, dtype=np.int64)
        for bv in range(nb):
            m = (bo == bv) | (bn == bv)
            if np.any(m):
                cmin[bv] = int(C_val[m].min())
                cmax[bv] = int(C_val[m].max())
        # WHOA!! CHECK IF `C_approx(b) = (3 * b^2 + a*b + c) >> shift` ALREADY FALLS INSIDE [cmax - 3, cmin] (exact!!)!
        # Recall: if we know `C_est(b)` such that `C_val - C_est(b) in {0, 1, 2, 3}` (i.e. `C_est(b) <= C_val <= C_est(b) + 3`),
        # then `h_true = (C_est(b) >> 2) + [(c1, c0) < (C_est(b) & 3)]`!!
        # CHECK IF `C_est(b) = cmin[b]` HAS `C_est(b) <= C_val <= C_est(b) + 3` -> YES (because max span == 3!!)!
        # NOW CHECK IF A TINY QUADRATIC `(3 * b^2 + k1 * b + k0) >> shift` SATISFIES `cmax[b] - 3 <= C_est(b) <= cmin[b]` FOR ALL b!!
        print(f"\n=== L = {L} (kb={kb}, nb={nb}) ALGEBRAIC POPULATE CHECK ===", flush=True)
        bv_arr = np.arange(nb, dtype=np.int64)
        valid = cmax >= 0
        lo_req = np.maximum(0, cmax - 3)
        hi_req = cmin
        found_q = False
        # For L=6 (kb=5, b in 0..31): C ~ 24 * (b/32)^2 = 3 * b^2 / 128!
        # For L=5 (kb=6, b in 0..63): C ~ 48 * (b/64)^2 = 3 * b^2 / 256!
        sh_q = 7 if L == 6 else 8
        for k1 in range(-16, 33):
            for k0 in range(-64, 129):
                est = (3 * bv_arr * bv_arr + k1 * bv_arr + k0) >> sh_q
                if np.all(est[valid] >= lo_req[valid]) and np.all(est[valid] <= hi_req[valid]):
                    print(f"  EXACT QUADRATIC POPULATE FOUND!! C_est(b) = (3*b^2 + {k1}*b + {k0}) >> {sh_q} (0 errors on ALL {len(P_uniq):,} P!!)", flush=True)
                    found_q = True
                    break
            if found_q:
                break
        if not found_q:
            # Check how many bins miss for best (k1, k0)
            best = (999, 0, 0)
            for k1 in range(-16, 33):
                for k0 in range(-64, 129):
                    est = (3 * bv_arr * bv_arr + k1 * bv_arr + k0) >> sh_q
                    miss = int(np.sum((est[valid] < lo_req[valid]) | (est[valid] > hi_req[valid])))
                    if miss < best[0]:
                        best = (miss, k1, k0)
            print(f"  Best quadratic (3*b^2 + {best[1]}*b + {best[2]}) >> {sh_q}: misses={best[0]} bins", flush=True)

        # Also check exact quadratic for RECOVER!
        # For L=6 (kb=6, nl=3, NO s): per=16, pos_q = (C>>1)*16 + (c0<<3) + (L_out>>3)
        # Need `q_est(b)` such that `max(pos_q[b]) - 15 <= q_est(b) <= min(pos_q[b])` (so `C>>1 = (pos_q - q_est + 15) >> 4`? Wait:
        #   `pos_q = (C>>1)*16 + rem` -> `C>>1 = (q_hi(b) - [rem > q_lo(b)])`, i.e., `q_est(b) <= pos_q <= q_est(b) + 15` ->
        #   `pos_q - q_est(b) in [0, 15]` -> `C>>1 = (q_est >> 4) + [rem < (q_est & 15)]`!!
        # CHECK IF `q_est(b)` FOR RECOVER IS ALSO A SIMPLE QUADRATIC IN `b`!!
        for use_s, r_kb, nl in ([(False, 6, 3)] if L == 6 else [(False, 8, 2), (True, 7, 2)]):
            r_sh = (B - 1) - r_kb
            bkey = ((mag_n >> r_sh) << 1) | s_bit if use_s else (mag_n >> r_sh)
            r_nb = 1 << (r_kb + int(use_s))
            per = 1 << (nl + 1)
            pos_q = (C_val >> 1) * per + ((c_lo & 1) << nl) + (L_out >> (L - nl))
            rmin = np.full(r_nb, 10**9, dtype=np.int64)
            rmax = np.full(r_nb, -1, dtype=np.int64)
            for bk in range(r_nb):
                m = (bkey == bk)
                if np.any(m):
                    rmin[bk] = int(pos_q[m].min()); rmax[bk] = int(pos_q[m].max())
            rv = rmax >= 0
            r_lo = np.maximum(0, rmax - (per - 1)); r_hi = rmin
            print(f"  [L={L} RECOVER use_s={use_s} kb={r_kb} nl={nl}]: span_max={int((rmax-rmin)[rv].max())}/{per}, max_q={int(r_hi[rv].max())}", flush=True)
            # Check quadratic `(3*b^2 + k1*b + k0 + ks*s) >> sh`!
            if not use_s:
                rb = np.arange(r_nb, dtype=np.int64)
                # C/2 * per: at max b (~2^r_kb), C/2 * per ~ 12*16 = 192 (L=6) or 24*8 = 192 (L=5)!
                # 3 * b^2 / 2^sh_r ~ 192 at b = 2^r_kb -> 3 * 2^(2*r_kb) / 192 = 2^(2*r_kb - 6) -> sh_r = 2*r_kb - 6!
                sh_r = 2 * r_kb - 6
                best_r = (999, 0, 0)
                for k1 in range(-32, 33):
                    for k0 in range(-64, 129):
                        est = (3 * rb * rb + k1 * rb + k0) >> sh_r
                        miss = int(np.sum((est[rv] < r_lo[rv]) | (est[rv] > r_hi[rv])))
                        if miss < best_r[0]:
                            best_r = (miss, k1, k0)
                print(f"    Best quad (3*b^2 + {best_r[1]}*b + {best_r[2]}) >> {sh_r}: misses={best_r[0]}/{int(rv.sum())} bins", flush=True)
            else:
                rb = np.arange(1 << r_kb, dtype=np.int64)
                sh_r = 2 * r_kb - 6
                # Separate s=0 and s=1!
                for sv in (0, 1):
                    idx_s = 2 * rb + sv
                    rvs = rv[idx_s]
                    best_r = (999, 0, 0)
                    for k1 in range(-48, 49):
                        for k0 in range(-128, 129):
                            est = (3 * rb * rb + k1 * rb + k0) >> sh_r
                            miss = int(np.sum((est[rvs] < r_lo[idx_s][rvs]) | (est[rvs] > r_hi[idx_s][rvs])))
                            if miss < best_r[0]:
                                best_r = (miss, k1, k0)
                    print(f"    s={sv} best quad (3*b^2 + {best_r[1]}*b + {best_r[2]}) >> {sh_r}: misses={best_r[0]}/{int(rvs.sum())} bins", flush=True)


if __name__ == "__main__":
    main()
