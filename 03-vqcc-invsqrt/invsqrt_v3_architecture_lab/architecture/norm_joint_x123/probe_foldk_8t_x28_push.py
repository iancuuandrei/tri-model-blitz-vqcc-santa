# SPDX-License-Identifier: Apache-2.0
"""Push FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!) via X28 PRE_FI + X28 PRE_EIGHT (PRE_EIGHT-first fits 36Q!!):
Earlier with just 1 seed on X26 (surv7=43, 94 rows!), Dual-(U,V) ALREADY hit min_err = 3!!
Here we run multi-seed search on X26/X27/X28 to get surv7_hi1 <= 36 (<= 87 rows on 29 dims!),
then hammer top candidates with Dual-(U,V) (both polarities) to hit min_err == 0 => EXACT 8.00-T FOLD_K!
"""
import os, sys, time, random, json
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

from exception import adjust_pre_div2
from scale import low_carries
from rare import cols
import endpoint_opt as eo
from probe_foldk_rank1_p8 import search_fi_min_k7_hi1

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    X26 = X28[:, :27]

    # Collect ultra-low surv7_hi1 PRE_FI across 5 seeds on X28 (and X26)!
    cand_fis = []
    seen_fi = set()
    for label, X_fi in [("X26", X26), ("X28", X28)]:
        for sd in (101, 202, 303, 404):
            rng = random.Random(sd)
            bfi = search_fi_min_k7_hi1(X_fi, k_orig, rng, n_u=2200)
            for s7, l0, la, lb in bfi[:6]:
                key = (label, l0, la, lb)
                if key not in seen_fi:
                    seen_fi.add(key)
                    cand_fis.append((s7, label, l0, la, lb))
            print(f"  [{label} sd={sd}] top3 surv7={ [r[0] for r in bfi[:3]] } ({time.time()-t0:.1f}s)", flush=True)

    cand_fis.sort(key=lambda z: z[0])
    print(f"\nTop 12 lowest surv7_hi1 PRE_FI: {[(r[0], r[1]) for r in cand_fis[:12]]}", flush=True)

    # Hammer top 12 with Dual-(U,V) (n_u=3500, BOTH polarities!) on X28!
    best_err = 99
    for idx, (s7, label, l0_m, la_m, lb_m) in enumerate(cand_fis[:12]):
        X_fi = X26 if label == "X26" else X28
        fi_v = eo._eval_mask(X_fi, l0_m) ^ (eo._eval_mask(X_fi, la_m) & eo._eval_mask(X_fi, lb_m))
        ix1 = np.flatnonzero(fi_v == 1)
        ix0 = np.flatnonzero(fi_v == 0)
        y8 = (k_orig[ix1] == 8).astype(np.uint8)
        y9 = (k_orig[ix0] == 9).astype(np.uint8)
        for flip in (True, False):
            ye = (1 - y8).astype(np.uint8) if flip else y8
            bp = eo._search_dual_q1(X28[ix1], ye, random.Random(7000 + idx * 10 + int(flip)), n_u=3500)
            me = bp[0][0] if bp else 99
            if me < best_err: best_err = me
            print(f"  FI#{idx:2d} ({label}, s7={s7:2d}, |hi1|={len(ix1):2d}) flip={str(flip):5s}: min_err={me:2d} (top3={[r[0] for r in bp[:3]]}) [{time.time()-t0:.1f}s]", flush=True)
            if me == 0:
                _, e8_l0, e8_la, e8_lb = bp[0]
                if flip: e8_l0 ^= 1
                # Verify PRE_EIGHT!
                got8 = eo._eval_mask(X28[ix1], e8_l0) ^ (eo._eval_mask(X28[ix1], e8_la) & eo._eval_mask(X28[ix1], e8_lb))
                assert np.array_equal(got8, y8)
                # Now solve Rank-1 PRE_NINE on X28[ix0] (12 pos vs ~154 neg)!
                bp9 = eo._search_dual_q1(X28[ix0], y9, random.Random(999), n_u=2500)
                print(f"  *** JACKPOT!! RANK-1 PRE_EIGHT FOUND (min_err == 0)!! Checking PRE_NINE: min_err={bp9[0][0] if bp9 else 99} ***", flush=True)
                if bp9 and bp9[0][0] == 0:
                    _, p9_l0, p9_la, p9_lb = bp9[0]
                    got9 = eo._eval_mask(X28[ix0], p9_l0) ^ (eo._eval_mask(X28[ix0], p9_la) & eo._eval_mask(X28[ix0], p9_lb))
                    assert np.array_equal(got9, y9)
                    sol = dict(
                        fi_domain=label,
                        fi_masks=(int(l0_m), int(la_m), int(lb_m)),
                        pre_eight_masks=(int(e8_l0), int(e8_la), int(e8_lb)),
                        pre_nine_masks=(int(p9_l0), int(p9_la), int(p9_lb)),
                        surv7_hi1=int(s7),
                    )
                    Path("architecture/norm_joint_x123/foldk_8t_masks.json").write_text(json.dumps(sol, indent=2) + "\n")
                    print("  *** SAVED VERIFIED 8.00-T FOLD_K (-1.00 T!!) TO foldk_8t_masks.json!! ***", flush=True)
                    return

    print(f"\nDone in {time.time()-t0:.2f}s! Overall best min_err = {best_err}")

if __name__ == "__main__":
    main()
