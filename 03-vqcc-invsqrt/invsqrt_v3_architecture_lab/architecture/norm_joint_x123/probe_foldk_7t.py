# SPDX-License-Identifier: Apache-2.0
"""Attack 4 / FOLD_K & END.class Phase-1 Probe:
Test whether FOLD_K rev (currently 9.00 T) can be dropped to 7.00 T or 8.00 T (-1.00 to -2.00 T!)
and END.class (currently 9.50 T) can be dropped to 8.50 T or 9.00 T (-0.50 to -1.00 T!) by:
  1. Checking Q1-first (g = [k >= 8] FIRST via Rank-1 Q1 + Rank-1/Rank-2 Q2, THEN p9!) on X28 (PRE)!
  2. Checking Rank-1 PRE_EIGHT on X27/X28 (currently 3.00 T stump -> 2.00 T rank-1 = -1.00 T!!)!
  3. Checking alternative CODE assignments on D[0..1] (all 6 permutations) AND D[0..2] (3 bits -> 42 choices!)
     to see if ANY CODE yields a 7.00 T FOLD_K rev + 9.00 T (or 8.50 T) END.class with ZERO margin loss!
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

from exception import adjust_pre_div2
from scale import low_carries
from rare import cols
from class_opt import one_product
import endpoint_opt as eo
import build_q36_back_end as bq
import bm_opt
from folded import correction
from numeric import M

def test_pre_q1_first(X28, k_orig, label="", seed=42):
    """Test Q1-first architecture on PRE (255 rows, 28 bits):
    Goal: compute g = [k >= 8] and i = [k == 8] given e = [k >= 7] (2.00 T).
    Cost breakdown:
      - e = and3(a, b, d): 2.00 T
      - Q1 (rank-1): 1.00 T; e1 = e & Q1: 1.00 T -> leaves 63 pos + surv7 neg!
      - If Q2 is Rank-1 (1 AND + 1 CCX = 2.00 T) and p9 is Affine (1 CCX = 1.00 T): TOTAL = 7.00 T (-2.00 T!!)
      - If Q2 is Rank-1 (2.00 T) and p9 is Rank-1 (2.00 T): TOTAL = 8.00 T (-1.00 T!!)
      - If Q2 is Rank-2 (3.00 T) and p9 is Affine (1.00 T): TOTAL = 8.00 T (-1.00 T!!)
      - Wait: what if p9 is AFFINE on x=1..63?! Check FIRST!!
    """
    rng = random.Random(seed)
    yk8 = (k_orig >= 8).astype(np.uint8)
    # 1. Check if p9 = [k != 9] on x=1..63 (63 rows) is AFFINE on X28 (or X27/X26)!!
    yp9 = (k_orig[:63] != 9).astype(np.uint8)
    sol_p9_aff, _ = eo._solve_with_null(X28[:63], yp9)
    print(f"[{label}] p9 on x=1..63 AFFINE on X28? {sol_p9_aff is not None}", flush=True)
    if sol_p9_aff is None:
        # Check rank-1 p9 on X28[:63]
        r1_p9 = eo._try_rank1_q2(X28[:63], yp9, rng, n_trials=200)
        print(f"  p9 Rank-1 on X28[:63]? {r1_p9 is not None}", flush=True)

    # 2. Search ultra-selective Rank-1 Q1 for yk8 on X28!
    best_q1 = eo._search_dual_q1(X28, yk8, rng, n_u=1600)
    print(f"  Top 5 Q1 neg_surv on X28: {[r[0] for r in best_q1[:5]]}", flush=True)
    r1_hit = None
    r2_hit = None
    for surv, l0_m, la_m, lb_m in best_q1[:16]:
        q1_v = eo._eval_mask(X28, l0_m) ^ (eo._eval_mask(X28, la_m) & eo._eval_mask(X28, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        if r1_hit is None:
            r1 = eo._try_rank1_q2(X28[s_ix], yk8[s_ix], rng, n_trials=500)
            if r1 is not None:
                r1_hit = (surv, (l0_m, la_m, lb_m), r1)
                print(f"  *** JACKPOT! Rank-1 Q2 on X28 (surv={surv})!! ***", flush=True)
        if r2_hit is None:
            r2 = eo._try_rank2_q2(X28[s_ix], yk8[s_ix], rng, n_trials=600)
            if r2 is not None:
                r2_hit = (surv, (l0_m, la_m, lb_m), r2)
                print(f"  *** FOUND Rank-2 Q2 on X28 (surv={surv})!! ***", flush=True)
        if r1_hit is not None:
            break
    return sol_p9_aff is not None, best_q1[0][0] if best_q1 else 999, r1_hit, r2_hit

def test_existing_and_alt_codes():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])

    print("=== 1. Testing Q1-first on EXISTING skip CODE=(0,1,2) (X28 PRE) ===", flush=True)
    test_pre_q1_first(X28, k_orig, label="SKIP_CODE_(0,1,2)")

    print("\n=== 2. Testing Rank-2 Q2 on EXISTING champion_config POST (30 bits) ===", flush=True)
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    print(f"  Current champion unscale q2_kind = {cfg['unscale_masks']['q2_kind']}, q1_neg_surv = {cfg['unscale_masks'].get('q1_neg_surv')}")
    # Try more trials on Rank-2 Q2 for champion_config!
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    post = cols(y, 25) + cols(v_arr, 3) + cols(r, 2)
    X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])
    yk8 = (k_orig >= 8).astype(np.uint8)
    rng = random.Random(12345)
    best_q1_post = eo._search_dual_q1(X_post, yk8, rng, n_u=2400)
    print(f"  POST top 8 Q1 neg_surv: {[row[0] for row in best_q1_post[:8]]}", flush=True)
    for surv, l0_m, la_m, lb_m in best_q1_post[:8]:
        q1_v = eo._eval_mask(X_post, l0_m) ^ (eo._eval_mask(X_post, la_m) & eo._eval_mask(X_post, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        r2 = eo._try_rank2_q2(X_post[s_ix], yk8[s_ix], rng, n_trials=2000)
        if r2 is not None:
            print(f"  *** JACKPOT!! FOUND 9.00-T Rank-2 Q2 for EXISTING champion_config (surv={surv}, -0.50 T FREE!!) ***", flush=True)
            break
    else:
        print("  No Rank-2 Q2 found on existing POST in 8 x 2000 trials.", flush=True)

    print("\n=== 3. Testing Rank-1 PRE_EIGHT on X27 (D+v+c2+c3) and X28 for EXISTING PRE_FI ===", flush=True)
    # Check if PRE_EIGHT (separating k=8 from {k=7 : fi==1}) can be Rank-1 (2.00 T instead of 3.00 T!)
    from scale import PRE_FI, _fi_from_masks, projection
    fi = _fi_from_masks(28, PRE_FI)
    hi = projection(pre, fi)
    # On hi == 1, k=8 has 51 rows (target=1) and k=7 has sum(hi[63:]) rows (target=0)!
    ix_hi1 = np.flatnonzero(hi == 1)
    y_e8 = (k_orig[ix_hi1] == 8).astype(np.uint8)
    print(f"  Existing PRE_FI: |hi==1| = {len(ix_hi1)} ({int(y_e8.sum())} k=8 + {len(ix_hi1)-int(y_e8.sum())} k=7)")
    r1_e8 = eo._try_rank1_q2(X28[ix_hi1], y_e8, rng, n_trials=1000)
    print(f"  Rank-1 PRE_EIGHT on X28 (existing PRE_FI)? {r1_e8 is not None}", flush=True)

    print("\n=== 4. Testing ALL 6 CODE perms on D[0..1] for Affine p9 / Rank-1 Q2 / low surv7! ===", flush=True)
    # Base D_raw before CODE:
    D_raw = D_in ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    for c7, c8, c9 in [(0,1,2), (0,2,1), (0,1,3), (0,3,1), (0,2,3), (0,3,2)]:
        D_try = D_raw ^ np.array([c7, c8, c9], dtype=np.int64)[np.maximum(0, k_route - 7)]
        pre_t = cols(D_try & ((1 << 18) - 1), 18) + cols(v_arr, 7)
        pre_t += low_carries(pre_t)
        Xt = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre_t])
        sol_p9, _ = eo._solve_with_null(Xt[:63], (k_orig[:63] != 9).astype(np.uint8))
        # Also test if [k == 9] is affine against k=8, or [k>=8] Q1 surv!
        bq1 = eo._search_dual_q1(Xt, yk8, random.Random(77), n_u=600)
        print(f"  CODE=({c7},{c8},{c9}): p9_affine={sol_p9 is not None}, best_q1_surv={bq1[0][0] if bq1 else 999}", flush=True)

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    test_existing_and_alt_codes()
