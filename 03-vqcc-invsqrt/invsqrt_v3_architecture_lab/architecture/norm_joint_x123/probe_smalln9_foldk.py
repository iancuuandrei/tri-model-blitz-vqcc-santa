# SPDX-License-Identifier: Apache-2.0
"""Test SMALL_N at k = 9 (SMALL_N_9 = (4194303, 2376755, 2446327) etc. — 0.00 T extra in NORM!!):
Drops k=8 size from 51 -> 48 rows in FOLD_K AND changes x=1,2,3 rows in PRE & POST!
Tests:
  1. FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!): Rank-1 PRE_EIGHT on 48 k=8 vs <=32 k=7 rows!
  2. END.class 9.50 -> 9.00 T (-0.50 T!!): check Q1 surv & Rank-2 Q2!
"""
import os, sys, time, random
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from numeric import M
from scale import low_carries
from rare import cols
from folded import correction
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo
from probe_foldk_rank1_p8 import search_fi_min_k7_hi1

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    corr = correction()

    # Valid SMALL_N triples at k = 9 (all slack > 223M >> 40M, all distinct in low 4 bits and nonzero in low 16 bits!):
    sn9_list = [
        (4194303, 2376755, 2446327),
        (4194302, 2376755, 2446327),
        (1864135, 2376755, 2446327),
        (4194303, 1254598, 2446327),
        (1864135, 1254598, 2446327),
    ]
    x255 = np.arange(1, 256, dtype=np.int64)
    k_base, _, q_base, dr_base = M.norm_root(x255)
    rng = random.Random(20261230)

    for sn9 in sn9_list:
        q_all = q_base.copy(); dr_all = dr_base.copy(); k_all = k_base.copy()
        _, _, q3, dr3 = M.norm_root(np.array(sn9, dtype=np.int64))
        q_all[:3] = q3; dr_all[:3] = dr3; k_all[:3] = 9
        s_all, _ = M.div1(q_all, dr_all)
        D_all = M.div2_dividend(s_all, np.zeros_like(x255)) ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_all - 7)]
        v_all = q_all - 128
        pre = cols(D_all & ((1 << 18) - 1), 18) + cols(v_all, 7)
        pre += low_carries(pre)
        X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
        X27 = X28[:, :28]; X26 = X28[:, :27]
        # Note k=8 now has ONLY 48 rows (x=16..63), k=9 has 15 rows (x=1..15)!
        # Check if p9 = [k != 9] on x=1..63 is affine!
        yp9 = (k_all[:63] != 9).astype(np.uint8)
        p9_aff = eo._solve_with_null(X28[:63], yp9)[0] is not None
        best_fi = search_fi_min_k7_hi1(X26, k_all, rng, n_u=1400)
        top_s = [r[0] for r in best_fi[:5]]
        print(f"SMALL_N_9={sn9}: p9_aff={p9_aff}, X26 top5 surv7_hi1={top_s} (|hi1|={48+top_s[0]})", flush=True)
        # Check Dual-(U,V) min_err on X27 and X28 for top 3 FI!
        for idx, (s7, l0_m, la_m, lb_m) in enumerate(best_fi[:3]):
            fi_v = eo._eval_mask(X26, l0_m) ^ (eo._eval_mask(X26, la_m) & eo._eval_mask(X26, lb_m))
            ix1 = np.flatnonzero(fi_v == 1)
            y8 = (k_all[ix1] == 8).astype(np.uint8)
            bp = eo._search_dual_q1(X28[ix1], (1 - y8).astype(np.uint8), rng, n_u=1200)
            bp2 = eo._search_dual_q1(X28[ix1], y8, rng, n_u=1200)
            e1 = bp[0][0] if bp else 99; e2 = bp2[0][0] if bp2 else 99
            print(f"    FI#{idx}(s7={s7}): X28 PRE_EIGHT min_err(flip=T)={e1}, min_err(flip=F)={e2}", flush=True)
            if e1 == 0 or e2 == 0:
                print(f"    *** JACKPOT 8.00 T FOLD_K (-1.00 T!!) WITH SMALL_N_9={sn9}!! ***", flush=True)

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
