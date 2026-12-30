# SPDX-License-Identifier: Apache-2.0
"""DIRECTED RANK-2 Q2 SYNTHESIZER (solves 126x93 Rank-2 in seconds where random guessing fails at 2^-33!!):
  1. Immediately synthesize 9.00-T Rank-2 Q2 (-0.50 T!) for EXISTING champion_config POST (30 bits)!!
  2. ALSO test if deeper Dual-(U,V) on POST gets Rank-1 Q2 (8.00 T, -1.50 T!!).
  3. ALSO test if deeper Dual-(U,V) on PRE X26/X27/X28 gets surv7_hi1 <= 32 -> Rank-1 PRE_EIGHT (8.00 T FOLD_K, -1.00 T!!)!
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
from folded import correction
from rare import cols
from scale import low_carries
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo

def solve_directed_rank2(X_sub, y_sub, rng, n_u=2500):
    """Directed Rank-2 synthesizer: Q2 = L0 ^ (A1 & B1) ^ (A2 & B2) == y_sub!
    Step 1: Use Dual-(U, V) to find Rank-1 P1 = L0 ^ (A1 & B1) that equals 1 on ALL positives
            and leaves ONLY <= D-1 surviving negatives (err_ix = {neg : P1 == 1})!
            (Also tries flipped polarity: P1 = 0 on ALL negatives, err_ix = {pos : P1 == 0}!)
    Step 2: Solve A2 = 1 on ALL err_ix (<= D-1 eqs in D dims -> huge nullspace!),
            pick A2 minimizing |A2 == 1 on non-err rows|, then linearly solve B2 on {A2 == 1}!!
    """
    M, D = X_sub.shape
    cols_pk = [eo._pack(X_sub[:, j]) for j in range(D)]

    for flip in (False, True):
        y_eff = (1 - y_sub) if flip else y_sub
        # Find top 30 Rank-1 P1 = L0 ^ (A1 & B1) with P1 == 1 on all y_eff == 1 and minimal survivors on y_eff == 0!
        best_p1 = eo._search_dual_q1(X_sub, y_eff, rng, n_u=n_u)
        if not best_p1:
            continue
        print(f"    [directed_r2 flip={flip}] best P1 err_count = {[r[0] for r in best_p1[:8]]}", flush=True)
        for surv, l0_m, a1_m, b1_m in best_p1:
            if surv == 0:
                l0_f = l0_m ^ (1 if flip else 0)
                return ("RANK1", int(l0_f), int(a1_m), int(b1_m))
            if surv > D - 1:
                continue
            p1_v = eo._eval_mask(X_sub, l0_m) ^ (eo._eval_mask(X_sub, a1_m) & eo._eval_mask(X_sub, b1_m))
            err = (p1_v ^ y_eff).astype(np.uint8)
            err_ix = np.flatnonzero(err == 1)
            assert len(err_ix) == surv
            err_pk = eo._pack(err)
            # Solve A2 == 1 on err_ix!
            sol_a, nulls_a = eo._solve_with_null(X_sub[err_ix], np.ones(len(err_ix), dtype=np.uint8))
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
            # Search nullspace for A2 with minimal weight on non-err rows!
            lim = (1 << ka) if ka <= 10 else 2048
            cands_a = []
            for step in range(lim):
                cm = step if ka <= 10 else rng.getrandbits(ka)
                va = base_a; am = sol_a
                for bi in range(ka):
                    if (cm >> bi) & 1: va ^= na_vecs[bi]; am ^= nulls_a[bi]
                if am <= 1: continue
                wt = va.bit_count()
                if wt <= D + 6:
                    cands_a.append((wt, am, va))
            cands_a.sort(key=lambda z: z[0])
            for wt, a2_m, va in cands_a[:40]:
                # Solve B2 linearly on {va == 1}: B2 == err on {va == 1}!
                from prefix import solve as gf2_solve
                b2_m = gf2_solve([c & va for c in cols_pk], err_pk & va)
                if b2_m is not None and b2_m > 1:
                    l0_f = l0_m ^ (1 if flip else 0)
                    q2 = (
                        eo._eval_mask(X_sub, l0_f)
                        ^ (eo._eval_mask(X_sub, a1_m) & eo._eval_mask(X_sub, b1_m))
                        ^ (eo._eval_mask(X_sub, a2_m) & eo._eval_mask(X_sub, b2_m))
                    )
                    assert np.array_equal(q2, y_sub)
                    return ("RANK2", int(l0_f), int(a1_m), int(b1_m), int(a2_m), int(b2_m))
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

    post = cols(y, 25) + cols(v_arr, 3) + cols(r, 2)
    X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])
    yk8 = (k_orig >= 8).astype(np.uint8)

    print("=== 1. Directed Rank-2 Q2 for EXISTING champion_config POST (END.class 9.50 -> 9.00 T!!) ===", flush=True)
    rng = random.Random(20261230)
    bq1 = eo._search_dual_q1(X_post, yk8, rng, n_u=3500)
    print(f"  POST top 10 Q1 neg_surv = {[z[0] for z in bq1[:10]]} ({time.time()-t0:.1f}s)", flush=True)
    for idx, (surv, l0_m, la_m, lb_m) in enumerate(bq1[:12]):
        q1_v = eo._eval_mask(X_post, l0_m) ^ (eo._eval_mask(X_post, la_m) & eo._eval_mask(X_post, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        print(f"  Trying POST Q1 #{idx} (surv={surv}, |sub|={len(s_ix)})...", flush=True)
        res = solve_directed_rank2(X_post[s_ix], yk8[s_ix], rng, n_u=2200)
        if res is not None:
            print(f"\n  *** JACKPOT!! FOUND {res[0]} Q2 FOR EXISTING champion_config POST (END.class = {'8.00' if res[0]=='RANK1' else '9.00'} T!!) ***", flush=True)
            print(f"      Q1 = {(l0_m, la_m, lb_m)} (surv={surv})")
            print(f"      Q2 = {res}")
            # Verify with endpoint_opt.verify_unscale_masks!
            if res[0] == "RANK2":
                masks = dict(
                    n_bits=30,
                    q1_masks=(int(l0_m), int(la_m), int(lb_m)),
                    q2_kind="rank2",
                    q2_masks=res[1:],
                    p9=cfg["unscale_masks"]["p9"],
                    q1_neg_surv=int(surv),
                )
                assert eo.verify_unscale_masks(masks, taps=taps)
                print("      *** endpoint_opt.verify_unscale_masks PASSED 100%!! (-0.50 T IN THE BANK!!) ***", flush=True)
            break

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
