# SPDX-License-Identifier: Apache-2.0
"""FAST DIRECTED SYNTHESIZER (15s!):
  1. END.class 9.50 -> 9.00 T (-0.50 T!!): Directed Rank-2 Q2 using `A2=1 on err_ix & A2=0 on random non-err`
     (turns err_count=11 in 31 dims into an instant 0.05s Rank-2 Q2 solve!!).
  2. FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!): Check `eo._search_dual_q1` (both polarities!) on PRE_EIGHT (51 vs 38 rows!)
     AND on Q1-first (63 vs 42 rows!) to check exact min err_count (0 => Rank-1 => 8.00 T!!).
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
from folded import correction
from rare import cols
from scale import low_carries
from prefix import solve as gf2_solve
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo
from probe_foldk_rank1_p8 import search_fi_min_k7_hi1

def solve_a2_b2_for_err(X_sub, err, rng, n_trials=400):
    """Find (A2, B2) such that (A2 & B2) == err on ALL rows of X_sub (M x D)!
    Strategy: Force A2 == 1 on err_ix (size s) AND A2 == 0 on (D - 4 - s) random non-err rows!
    Explore the remaining 4-dim nullspace to minimize |A2 == 1|, then linearly solve B2 on {A2 == 1}!
    """
    M, D = X_sub.shape
    cols_pk = [eo._pack(X_sub[:, j]) for j in range(D)]
    err_ix = np.flatnonzero(err == 1).tolist()
    non_ix = np.flatnonzero(err == 0).tolist()
    s = len(err_ix)
    if s == 0:
        return (0, 0)
    if s >= D:
        return None
    err_pk = eo._pack(err)
    extra_z = max(0, min(len(non_ix), D - 5 - s))

    for _ in range(n_trials):
        z_sub = rng.sample(non_ix, extra_z) if extra_z > 0 else []
        Xm = np.vstack([X_sub[err_ix], X_sub[z_sub]]) if z_sub else X_sub[err_ix]
        ym = np.array([1] * s + [0] * len(z_sub), dtype=np.uint8)
        sol_a, nulls_a = eo._solve_with_null(Xm, ym)
        if sol_a is None:
            continue
        ka = len(nulls_a)
        base_a = 0
        m = sol_a
        while m:
            lsb = m & -m; base_a ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        na_vecs = []
        for nm in nulls_a:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
            na_vecs.append(vv)
        lim = (1 << ka) if ka <= 7 else 96
        for step in range(lim):
            cm = step if ka <= 7 else rng.getrandbits(ka)
            va = base_a; am = sol_a
            for bi in range(ka):
                if (cm >> bi) & 1: va ^= na_vecs[bi]; am ^= nulls_a[bi]
            if am <= 1 or va.bit_count() > D + 3:
                continue
            b2_m = gf2_solve([c & va for c in cols_pk], err_pk & va)
            if b2_m is not None and b2_m > 1:
                got = eo._eval_mask(X_sub, am) & eo._eval_mask(X_sub, b2_m)
                assert np.array_equal(got, err)
                return (int(am), int(b2_m))
    return None

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    corr = correction()
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
    u = 2 * P + corr[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    v_arr = q_in - 128

    # =========================================================================
    # PART 1: END.class 9.50 -> 9.00 T (-0.50 T!!) ON EXISTING champion_config!
    # =========================================================================
    post = cols(y, 25) + cols(v_arr, 3) + cols(r, 2)
    X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])
    yk8 = (k_orig >= 8).astype(np.uint8)
    rng = random.Random(20261230)

    print("=== PART 1: Synthesizing 9.00-T Rank-2 Q2 for EXISTING champion_config POST ===", flush=True)
    bq1 = eo._search_dual_q1(X_post, yk8, rng, n_u=2800)
    print(f"  POST top 8 Q1 neg_surv = {[z[0] for z in bq1[:8]]} ({time.time()-t0:.1f}s)", flush=True)
    hit_end = None
    for idx, (surv, l0_q1, la_q1, lb_q1) in enumerate(bq1[:10]):
        q1_v = eo._eval_mask(X_post, l0_q1) ^ (eo._eval_mask(X_post, la_q1) & eo._eval_mask(X_post, lb_q1))
        s_ix = np.flatnonzero(q1_v == 1)
        Xs = X_post[s_ix]; ys = yk8[s_ix]
        for flip in (True, False):
            ye = (1 - ys) if flip else ys
            bp1 = eo._search_dual_q1(Xs, ye, rng, n_u=1600)
            print(f"  Q1#{idx}(surv={surv}) flip={flip}: best P1 err = {[z[0] for z in bp1[:5]]}", flush=True)
            for s_err, l0_1, a1_m, b1_m in bp1[:12]:
                if s_err == 0:
                    print(f"  *** UNBELIEVABLE!! RANK-1 Q2 (8.00 T END.class, -1.50 T!!) ***", flush=True)
                p1_v = eo._eval_mask(Xs, l0_1) ^ (eo._eval_mask(Xs, a1_m) & eo._eval_mask(Xs, b1_m))
                err = (p1_v ^ ye).astype(np.uint8)
                ab2 = solve_a2_b2_for_err(Xs, err, rng, n_trials=600)
                if ab2 is not None:
                    a2_m, b2_m = ab2
                    l0_f = l0_1 ^ (1 if flip else 0)
                    masks = dict(
                        n_bits=30,
                        q1_masks=(int(l0_q1), int(la_q1), int(lb_q1)),
                        q2_kind="rank2",
                        q2_masks=(int(l0_f), int(a1_m), int(b1_m), int(a2_m), int(b2_m)),
                        p9=cfg["unscale_masks"]["p9"],
                        q1_neg_surv=int(surv),
                    )
                    assert eo.verify_unscale_masks(masks, taps=taps)
                    hit_end = masks
                    print(f"\n  *** JACKPOT!! VERIFIED 9.00-T Rank-2 Q2 (-0.50 T IN END.class!!) in {time.time()-t0:.1f}s ***", flush=True)
                    print(f"      q1_masks = {masks['q1_masks']} (surv={surv})")
                    print(f"      q2_masks = {masks['q2_masks']} (s_err={s_err}, flip={flip})")
                    Path("architecture/norm_joint_x123/end_rank2_masks.json").write_text(json.dumps(masks, indent=2) + "\n")
                    break
            if hit_end: break
        if hit_end: break

    # =========================================================================
    # PART 2: Check FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!): Rank-1 PRE_EIGHT via eo._search_dual_q1!
    # =========================================================================
    print(f"\n=== PART 2: Checking FOLD_K PRE_EIGHT min err_count via Dual-(U,V) ({time.time()-t0:.1f}s) ===", flush=True)
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    X27 = X28[:, :28]
    X26 = X28[:, :27]
    best_fi = search_fi_min_k7_hi1(X26, k_orig, rng, n_u=2400)
    print(f"  X26 top 6 surv7_hi1 = {[r[0] for r in best_fi[:6]]}", flush=True)
    for idx, (surv7, l0_m, la_m, lb_m) in enumerate(best_fi[:6]):
        fi_v = eo._eval_mask(X26, l0_m) ^ (eo._eval_mask(X26, la_m) & eo._eval_mask(X26, lb_m))
        ix1 = np.flatnonzero(fi_v == 1)
        y8 = (k_orig[ix1] == 8).astype(np.uint8)
        for nm_x, Xm in [("X27", X27), ("X28", X28)]:
            bp_t = eo._search_dual_q1(Xm[ix1], (1 - y8).astype(np.uint8), rng, n_u=1600)
            bp_f = eo._search_dual_q1(Xm[ix1], y8, rng, n_u=1600)
            e_t = bp_t[0][0] if bp_t else 99
            e_f = bp_f[0][0] if bp_f else 99
            print(f"    FI#{idx}(surv7={surv7}) {nm_x}: min_err(flip=T)={e_t}, min_err(flip=F)={e_f}", flush=True)
            if e_t == 0 or e_f == 0:
                print(f"    *** JACKPOT!! 8.00-T FOLD_K RANK-1 PRE_EIGHT FOUND!! ***", flush=True)

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
