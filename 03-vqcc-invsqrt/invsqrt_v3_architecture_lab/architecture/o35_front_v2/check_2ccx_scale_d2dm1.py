# SPDX-License-Identifier: Apache-2.0
"""5s diagnostic of EVERY x in 1..63 on f5_aall_d2dm1 (ext=s13_v0) to see why x=30 (k=8) and x=15 (k=9)
behaved as they did, and whether a 2-CCX or mod-4/bit-split SCALE_fwd fixes ALL x=1..63 cleanly!"""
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
from verify_full_domain_taps import eval_cubic_unclamped, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
db = np.load(HERE / "p_f5_aall_d2dm1.npy", mmap_mode="r")
p = db["p"][:63].astype(np.int64); q = db["q"][:63].astype(np.int64); k = db["k"][:63].astype(np.int64)
Praw = p ^ np.where(k == 8, 1, np.where(k == 9, 2, 0))

for L, ub in [(6, 0), (6, 1), (7, 0)]:
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    fe_g = (sq_g + c3_g + ub) & ~1
    tol63 = ref["tol"][:63]
    print(f"\n=== f5_aall_d2dm1 x=1..63 (L={L}, ub={ub:+d}) ===")
    for i in range(63):
        rats = []
        for d in (0, 1, 2, 3):
            Pi = Praw[i] ^ d
            u0 = 2 * Pi + fe_g[(Pi >> L) + half_n]
            y0, _ = E.main_m(np.array([q[i]]), np.array([u0]), 6); w0 = T.obs_standard(y0, np.array([k[i]]))[0]
            y1, _ = E.main_m(np.array([q[i]]), np.array([u0 | 1]), 6); w1 = T.obs_standard(y1, np.array([k[i]]))[0]
            e0 = ((np.uint64(w0) << 28) - ref["ref"][i]).view(np.int64) + apply(np.array([w0]), BASE_CFG["delta"])[0]
            e1 = ((np.uint64(w1) << 28) - ref["ref"][i]).view(np.int64) + apply(np.array([w1]), BASE_CFG["delta"])[0]
            r = float(min(abs(int(e0)), abs(int(e1))) / tol63[i])
            rats.append(r)
        if max(rats[1], rats[2]) > 0.85 or rats[3] > 1.0:
            ok_ds = [d for d in (1, 2, 3) if rats[d] < 0.95]
            if rats[1 if k[i]==8 else 2] > 0.85:
                print(f"  x={i+1:2d} k={k[i]} v={q[i]-64:06b} Praw={Praw[i]:8d}(m4={Praw[i]&3}) | r(d=0,1,2,3)={[round(z,3) for z in rats]} | ok_nz={ok_ds}")
