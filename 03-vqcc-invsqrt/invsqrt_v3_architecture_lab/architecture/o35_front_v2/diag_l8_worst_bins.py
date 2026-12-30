# SPDX-License-Identifier: Apache-2.0
"""5-second diagnostic: WHY did L=8 LP_4q_odd get -0.982 U on f5_aall and -0.629 U on f5_aall_f22
when min(bin_hi - bin_lo) was +1.193 U and +1.802 U? Print the exact worst 15 bins!"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, test_centered as T
from short_parity import apply, N
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
L = 8; B = 12; half_n = 1 << 11; so = 11
tg = np.arange(-half_n, half_n, dtype=np.int64)
Zg = z_bits(tg, B)
sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
tf = (2.0 * tg + 1.0) * (2.0 ** (L - 27))
f_ex = (1 << 27) * (tf**2 / (1.0 - tf))  # exact smooth f(T8)

for name, path in [("f5_aall", HERE / "p_f5_aall_d2base.npy"), ("f5_aall_f22", HERE / "p_f5_aall_f22.npy")]:
    db = np.load(path, mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    c3_old = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    f_init = (sq_g + c3_old) & ~1
    uA = np.clip(2 * p + f_init[(p >> L) + half_n], -(1 << 20), (1 << 20) - 4)
    wA = np.empty(N, np.int64); wB = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = uA[sl]
        yA, _ = E.main_m(qs, us, 6); wA[sl] = T.obs_standard(yA, ks)
        yB, _ = E.main_m(qs, us + 16, 6); wB[sl] = T.obs_standard(yB, ks)
    eA = ((wA.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wA, BASE_CFG["delta"])
    eB = ((wB.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wB, BASE_CFG["delta"])
    slope = (eB - eA).astype(np.float64) / 16.0
    tol = ref["tol"].astype(np.float64)
    u_star = uA.astype(np.float64) - eA.astype(np.float64) / slope
    rad = tol / np.abs(slope)
    f_lo = u_star - 2.0 * p - rad - 1.0
    f_hi = u_star - 2.0 * p + rad
    T8 = (p >> L) + half_n
    bin_lo = np.full(1 << B, -1e18); bin_hi = np.full(1 << B, +1e18)
    np.maximum.at(bin_lo, T8, f_lo); np.minimum.at(bin_hi, T8, f_hi)
    valid = bin_lo > -1e17
    idx = np.flatnonzero(valid)

    # Check exact smooth f_ex(T8) against [bin_lo, bin_hi]!
    slk_ex = np.minimum(f_ex[idx] - bin_lo[idx], bin_hi[idx] - f_ex[idx])
    print(f"\n=== {name}: exact smooth f_ex(T8) min_slack = {slk_ex.min():+.3f} U (neg bins = {int(np.sum(slk_ex<0))}) ===")
    # Also check f_ex(T8) + const shift!
    best_sh = max((float(np.minimum(f_ex[idx]+sh - bin_lo[idx], bin_hi[idx] - (f_ex[idx]+sh)).min()), sh) for sh in np.linspace(-3, 3, 61))
    print(f"  Best constant shift of f_ex: sh={best_sh[1]:+.2f} -> min_slack={best_sh[0]:+.3f} U")
    # Print worst 12 bins of f_ex + best_sh[1] AND the exact x causing bin_lo / bin_hi!
    sh = best_sh[1]
    slk2 = np.minimum(f_ex[idx]+sh - bin_lo[idx], bin_hi[idx] - (f_ex[idx]+sh))
    for r in np.argsort(slk2)[:12]:
        bi = int(idx[r])
        tval = int(tg[bi])
        # Find worst x in this bin
        xs_in = np.flatnonzero(T8 == bi)
        x_lo = int(xs_in[np.argmax(f_lo[xs_in])]) + 1
        x_hi = int(xs_in[np.argmin(f_hi[xs_in])]) + 1
        print(f"    T8={tval:+5d} (|T8|={abs(tval):4d}) | cnt={len(xs_in):4d} | slk={slk2[r]:+.3f}U | [lo,hi]-sq=[{bin_lo[bi]-sq_g[bi]:+7.2f},{bin_hi[bi]-sq_g[bi]:+7.2f}] f_ex-sq={f_ex[bi]-sq_g[bi]:+6.2f} | x_lo={x_lo}(k={k[x_lo-1]}) x_hi={x_hi}(k={k[x_hi-1]})")
