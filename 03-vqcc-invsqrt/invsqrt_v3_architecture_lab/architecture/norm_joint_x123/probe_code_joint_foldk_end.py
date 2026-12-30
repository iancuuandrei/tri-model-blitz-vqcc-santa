# SPDX-License-Identifier: Apache-2.0
"""GOLDMINE #2: Joint FOLD_K (9.00 -> <= 7-8 T) + END.class (9.50 -> <= 8.5-9.0 T) + CODE co-optimization!
Tests:
  1. All 42 distinct nonzero (c8, c9) CODE masks on D[0..2] (3 bits -> 0.00 T in FOLD_K fwd!)
     checking:
       (a) exact slack on x = 1..255 (ZERO margin drop vs 40,032,813!),
       (b) FOLD_K rev: Q1-first (g=[k>=8] via Q1 + Q2, then p9 -> 7.00 or 8.00 T!) AND PRE_FI + PRE_NINE + PRE_EIGHT (<= 8.00 T!),
       (c) END.class: Rank-2 Q2 (9.00 T -> -0.50 T!) or Rank-1 Q2 (8.00 T -> -1.50 T!) on POST (30 bits)!
  2. Also checks if ANY CODE mask makes PRE_NINE affine (saving -1.00 T in FOLD_K rev!) or p9 affine on POST (saving -1.00 T in END.class!)!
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

from numeric import M, reference
from exception import adjust_pre_div2, offset
from folded import correction
from scale import low_carries
from rare import cols
from router import observable
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    coeff = eo.fit_bareiss(cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"])
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    margin = int(coeff["margin"])
    corr = correction()

    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, _, D_skip, k_orig = adjust_pre_div2(x255)
    D_raw = D_skip ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    v_arr = q_in - 128
    t_ref, tol = reference(x255)
    ofs = offset(x255).astype(np.uint64) << np.uint64(61)
    yk8 = (k_orig >= 8).astype(np.uint8)
    yp9 = (k_route[:63] != 9).astype(np.uint8)

    # First filter ALL (c8, c9) in {1..7}^2 (c8 != c9) that pass exact slack >= margin on x=1..255!
    valid_codes = []
    for c8 in range(1, 8):
        for c9 in range(1, 8):
            if c8 == c9: continue
            code_arr = np.array([0, c8, c9], dtype=np.int64)[np.maximum(0, k_route - 7)]
            D_try = D_raw ^ code_arr
            z, _ = M.div2(q_in, D_try)
            _, P = M.quotient(z)
            if np.any((P < -262144) | (P >= 262144)): continue
            u = 2 * P + corr[(P >> 7) + 2048]
            if np.any((u < -524288) | (u >= 524288) | ((u ^ P) < 0)): continue
            y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
            w = eo.observable(y, k_route, fmask=cfg["fmask"])
            A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64) + ofs
            err = (phi - t_ref).view(np.int64)
            min_sl = int((tol - np.abs(err)).min())
            if min_sl >= margin:
                # Verify uniqueness of PRE and POST on x=1..255!
                pre_k = {(int(D_try[i]), int(v_arr[i])) for i in range(255)}
                post_k = {(int(y[i] & ((1<<25)-1)), int(v_arr[i]&7), int(r[i])) for i in range(255)}
                if len(pre_k) == 255 and len(post_k) == 255:
                    valid_codes.append((c8, c9, min_sl, D_try, y, r))

    print(f"Valid margin-preserving (0, c8, c9) codes on D[0..2]: {len(valid_codes)}/42 ({time.time()-t0:.2f}s)", flush=True)
    for c8, c9, min_sl, _, _, _ in valid_codes[:10]:
        print(f"  (0, {c8}, {c9}): min_slack_255 = {min_sl:,} (vs margin {margin:,})")

    # Screen ALL valid codes for:
    #  1) POST p9 affine (saves -1.00 T in END.class!)
    #  2) POST Q1 best_surv -> Rank-2 Q2 (9.00 T, saves -0.50 T in END.class!)
    #  3) PRE p9 affine (saves -1.00 T in FOLD_K!)
    #  4) PRE Q1 best_surv -> Rank-1 or Rank-2 Q2 (7.00 or 8.00 T in FOLD_K!)
    print("\n=== Screening ALL valid codes on BOTH PRE (FOLD_K) and POST (END.class) ===", flush=True)
    best_post = []
    best_pre = []
    for c8, c9, min_sl, D_try, y, r in valid_codes:
        rng = random.Random(1000 + c8 * 10 + c9)
        pre = cols(D_try & ((1 << 18) - 1), 18) + cols(v_arr, 7)
        pre += low_carries(pre)
        X_pre = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
        post = cols(y, 25) + cols(v_arr, 3) + cols(r, 2)
        X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])

        pre_p9_aff = eo._solve_with_null(X_pre[:63], yp9)[0] is not None
        post_p9_aff = eo._solve_with_null(X_post[:63], yp9)[0] is not None

        q1_pre = eo._search_dual_q1(X_pre, yk8, rng, n_u=450)
        q1_post = eo._search_dual_q1(X_post, yk8, rng, n_u=450)
        s_pre = q1_pre[0][0] if q1_pre else 999
        s_post = q1_post[0][0] if q1_post else 999

        # Quick check Rank-2 Q2 on POST if s_post <= 58!
        r2_post = None
        if s_post <= 60:
            for surv, l0_m, la_m, lb_m in q1_post[:4]:
                q1_v = eo._eval_mask(X_post, l0_m) ^ (eo._eval_mask(X_post, la_m) & eo._eval_mask(X_post, lb_m))
                s_ix = np.flatnonzero(q1_v == 1)
                r2 = eo._try_rank2_q2(X_post[s_ix], yk8[s_ix], rng, n_trials=600)
                if r2 is not None:
                    r2_post = (surv, (l0_m, la_m, lb_m), r2)
                    break

        # Quick check Rank-1 Q2 / Rank-2 Q2 on PRE if s_pre <= 42!
        r1_pre = None
        r2_pre = None
        if s_pre <= 45:
            for surv, l0_m, la_m, lb_m in q1_pre[:4]:
                q1_v = eo._eval_mask(X_pre, l0_m) ^ (eo._eval_mask(X_pre, la_m) & eo._eval_mask(X_pre, lb_m))
                s_ix = np.flatnonzero(q1_v == 1)
                if r1_pre is None:
                    r1 = eo._try_rank1_q2(X_pre[s_ix], yk8[s_ix], rng, n_trials=200)
                    if r1 is not None:
                        r1_pre = (surv, (l0_m, la_m, lb_m), r1)
                if r2_pre is None:
                    r2 = eo._try_rank2_q2(X_pre[s_ix], yk8[s_ix], rng, n_trials=300)
                    if r2 is not None:
                        r2_pre = (surv, (l0_m, la_m, lb_m), r2)

        tag = ""
        if pre_p9_aff or post_p9_aff or r2_post or r1_pre or r2_pre:
            tag = " *** HIT!! ***"
        print(f"  CODE=(0,{c8},{c9}): PRE(p9_aff={int(pre_p9_aff)}, q1={s_pre:2d}, r1={r1_pre is not None}, r2={r2_pre is not None}) | "
              f"POST(p9_aff={int(post_p9_aff)}, q1={s_post:2d}, r2={r2_post is not None}){tag}", flush=True)
        best_pre.append((s_pre, c8, c9, pre_p9_aff, r1_pre is not None, r2_pre is not None))
        best_post.append((s_post, c8, c9, post_p9_aff, r2_post is not None))

    best_pre.sort(); best_post.sort()
    print(f"\nTop 5 PRE codes: {best_pre[:5]}")
    print(f"Top 5 POST codes: {best_post[:5]}")
    print(f"Total elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
