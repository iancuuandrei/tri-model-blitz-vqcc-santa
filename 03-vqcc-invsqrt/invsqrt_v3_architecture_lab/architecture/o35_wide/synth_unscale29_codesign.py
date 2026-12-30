#!/usr/bin/env python3
"""Co-designed (L0_base -> Q1 -> Q2) Dual+ISD synthesizer for:
1. m=7 29-bit END/unscale (NO q17!):
   - Pick L0_base with <= 16 errors on k>=8 (63 rows) and <= 96 errors on k==7 (192 rows).
   - Build rank-1 Q1 = L0 ^ (La & Lb) that is 1 on ALL 63 k>=8 rows AND specifically KILLS
     the k==7 error rows of L0_base (and keeps total surv small)!
   - Then |E(L0_base)| on surv drops to 16..24 -> w2 has |w2=1| <= 55 -> INSTANT 2-prod STUMP
     (and possibly even RANK-1 Q2 -> 8.0 T END/unscale, -1.5 T below Q36 skip!!)!
2. m=7 FOLD_K (28 bits: D[0..17] + v[0..6] + c2,c3,c4) compression check!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "o35_end"))

import scale, idle, folded, exception as E
from rare import cols
from class_opt import one_product
from prefix import solve
from synth_classifiers_v2 import pack, eval_mask, solve_with_null, try_rank1_q2
from synth_q2_isd import find_sparse_cover_affine

def check_indep3(m0, m1, m2):
    a0, a1, a2 = m0 >> 1, m1 >> 1, m2 >> 1
    return bool(a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2))

def codesign_unscale29():
    t0 = time.time()
    print("=== Co-designed (L0_base -> Q1 -> Q2) on m=7 29-bit END/unscale ===", flush=True)
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
    u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
    y255, r255 = idle.adjusted(q_in, u255, k_route)
    v255 = q_in - 128
    post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
    D = X.shape[1]  # 30
    yk8 = (k_orig >= 8).astype(np.uint8)
    pos_ix = np.flatnonzero(yk8 == 1)  # 0..62
    neg_ix = np.flatnonzero(yk8 == 0)  # 63..254
    X_pos = X[pos_ix]
    X_neg = X[neg_ix]
    Xp_cols = [pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [pack(X_neg[:, j]) for j in range(D)]
    all_p = (1 << 63) - 1
    all_n = (1 << 192) - 1

    rng = random.Random(77777)

    # Step 1: Build a pool of 2000 low-wp affine forms U (small weight on pos_ix)
    pool = []
    seen = set()
    for t in range(2500):
        tz = 26 if t % 3 == 0 else (27 if t % 3 == 1 else 25)
        sub = rng.sample(range(63), tz)
        _, nulls = solve_with_null(X_pos[sub], np.zeros(tz, dtype=np.uint8))
        if not nulls: continue
        k = len(nulls)
        lim = (1 << k) if k <= 6 else 48
        for step in range(1, lim):
            cm = step if k <= 6 else rng.randrange(1, 1 << k)
            um = 0
            for bi in range(k):
                if (cm >> bi) & 1: um ^= nulls[bi]
            if um <= 1 or um in seen: continue
            vp = 0; m = um
            while m:
                lsb = m & -m; vp ^= Xp_cols[lsb.bit_length() - 1]; m ^= lsb
            wp = vp.bit_count()
            if 1 <= wp <= 17:
                vn = 0; m = um
                while m:
                    lsb = m & -m; vn ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
                seen.add(um)
                pool.append((wp, vn.bit_count(), um, vp, vn))
    print(f"  Pool of {len(pool)} low-wp (<=17) forms built in {time.time()-t0:.2f}s (min wp={min(x[0] for x in pool)})", flush=True)

    # Step 2: Generate 40 low-error L0_base candidates (on k>=8, |err_pos| <= 12..16!)
    # Notice: L0_base = ~U where U is in pool!!
    # WAIT A SECOND!! If L0_base = ~U0 for a pool element U0 with wp = 10..14:
    #   On k>=8: L0_base == 1 on 63-wp rows (ONLY 10..14 errors on k>=8!!)
    #   On k==7: L0_base == 1 on 192 - wn0 rows (ONLY ~75..90 errors on k==7!!)!
    # EVEN BETTER: pick U0 with SMALLEST wp + SMALLEST (192 - wn0) (i.e. largest wn0 - 2*wp)!
    pool.sort(key=lambda x: x[1] - 3 * x[0], reverse=True)
    l0_cands = []
    for wp, wn, um, vp, vn in pool[:60]:
        # L0_base = um ^ 1: err on pos = vp (weight wp), err on neg = all_n ^ vn (weight 192 - wn)
        l0_cands.append((um ^ 1, vp, all_n ^ vn, wp, 192 - wn))
    print(f"  Top L0_base cands (|err_pos|, |err_neg|): {[(x[3], x[4]) for x in l0_cands[:10]]}", flush=True)

    # Step 3: For each L0_base, find Q1 = L0 ^ (La & Lb) killing MAX of err_neg (and neg overall)!
    found = {}
    for l0_idx, (l0_base, ep_mask, en_mask, ep_cnt, en_cnt) in enumerate(l0_cands[:35]):
        # Score pool elements by kills on en_mask (weight 6) + kills on neg overall (weight 1) - 5 * wp
        scored = sorted(pool, key=lambda x: 6 * (x[4] & en_mask).bit_count() + x[1] - 5 * x[0], reverse=True)[:220]
        best_q1s = []
        for i in range(min(100, len(scored))):
            wp1, wn1, u_m, vp1, vn1 = scored[i]
            for j in range(i + 1, len(scored)):
                wp2, wn2, v_m, vp2, vn2 = scored[j]
                if (vp1 & vp2) != 0 or wp1 + wp2 > 29:
                    continue
                min_en_surv = (en_mask & ~(vn1 | vn2)).bit_count()
                if ep_cnt + min_en_surv > 29:
                    continue
                su = [k for k in range(63) if (vp1 >> k) & 1]
                sv = [k for k in range(63) if (vp2 >> k) & 1]
                sol_la, nulls_la = solve_with_null(np.vstack([X_pos[su], X_pos[sv]]), np.array([1]*len(su) + [0]*len(sv), dtype=np.uint8))
                if sol_la is None: continue
                base_la = 0; m = sol_la
                while m:
                    lsb = m & -m; base_la ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
                nvecs = []
                for nm in nulls_la:
                    vv = 0; m = nm
                    while m:
                        lsb = m & -m; vv ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
                    nvecs.append(vv)
                kn = len(nulls_la)
                lim = (1 << kn) if kn <= 8 else 128
                best_sc = (999, 999); best_lam = sol_la
                for step in range(lim):
                    cm = step if kn <= 8 else rng.getrandbits(kn)
                    vla = base_la; lam = sol_la
                    for bi in range(kn):
                        if (cm >> bi) & 1: vla ^= nvecs[bi]; lam ^= nulls_la[bi]
                    kills = ((all_n ^ vla) & vn1) | (vla & vn2)
                    en_surv = (en_mask & ~kills).bit_count()
                    tot_err = ep_cnt + en_surv
                    tot_surv = 63 + (192 - kills.bit_count())
                    if (tot_err, tot_surv) < best_sc:
                        best_sc = (tot_err, tot_surv); best_lam = lam
                if best_sc[0] <= 29:
                    l0_m = u_m ^ 1; lb_m = (u_m ^ 1) ^ (v_m ^ 1)
                    best_q1s.append((best_sc[0], best_sc[1], (l0_m, best_lam, lb_m)))
        if not best_q1s:
            continue
        best_q1s.sort()
        print(f"  L0 #{l0_idx} (ep={ep_cnt}, en={en_cnt}): found {len(best_q1s)} Q1s! Top (|E|, M): {[(x[0], x[1]) for x in best_q1s[:6]]}", flush=True)
        for tot_err, M_surv, q1m in best_q1s[:10]:
            q1v = eval_mask(X, q1m[0]) ^ (eval_mask(X, q1m[1]) & eval_mask(X, q1m[2]))
            assert np.all(q1v[pos_ix] == 1)
            s_ix = np.flatnonzero(q1v == 1)
            Xs = X[s_ix]; ys = yk8[s_ix]
            # Polish l0_base with 1-bit greedy descent on Xs!
            l0_cur = l0_base
            err_arr = eval_mask(Xs, l0_cur) ^ ys
            while True:
                best_j = -1; best_e = int(err_arr.sum())
                for jj in range(D):
                    ne = int((err_arr ^ Xs[:, jj]).sum())
                    if ne < best_e: best_e = ne; best_j = jj
                if best_j < 0: break
                l0_cur ^= (1 << best_j); err_arr ^= Xs[:, best_j]
            E_idx = np.flatnonzero(err_arr == 1).tolist()
            G_idx = np.flatnonzero(err_arr == 0).tolist()
            tot_err = len(E_idx)
            if tot_err > 28: continue
            covers = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=16)
            if not covers: continue
            for av_w, wm, _ in covers:
                w1_ix = np.flatnonzero(eval_mask(Xs, wm) == 1)
                y_res = ys[w1_ix] ^ eval_mask(Xs[w1_ix], l0_cur)
                # Try Rank-1 Q2 first!!
                if "rank1" not in found:
                    f_sol, _ = solve_with_null(Xs[w1_ix], y_res)
                    if f_sol is not None:
                        q2v = eval_mask(X, l0_cur) ^ (eval_mask(X, wm) & eval_mask(X, f_sol))
                        assert np.array_equal(q1v & q2v, yk8)
                        print(f"    *** SUPER JACKPOT!! RANK-1 Q2_29 FOUND!! |E|={tot_err}, M={len(s_ix)}, |w=1|={len(w1_ix)} ({time.time()-t0:.2f}s) ***", flush=True)
                        found["rank1"] = dict(q1=list(q1m), q2=[l0_cur, wm, f_sol], E=tot_err, M=len(s_ix), w1=len(w1_ix))
                # Try 2-prod STUMP Q2!!
                if "stump" not in found and len(w1_ix) <= 72:
                    res = try_rank1_q2(Xs[w1_ix], y_res, rng, n_trials=2500)
                    if res is not None:
                        la_m, l0_m, lb_m, sub_t = res
                        if check_indep3(wm, la_m, lb_m):
                            st_tuple = (l0_cur, wm, l0_m, la_m, lb_m)
                            q2v = eval_mask(X, l0_cur) ^ (
                                eval_mask(X, wm) & (eval_mask(X, l0_m) ^ (eval_mask(X, la_m) & eval_mask(X, lb_m)))
                            )
                            assert np.array_equal(q1v & q2v, yk8)
                            print(f"    *** JACKPOT!! 2-PROD STUMP Q2_29 FOUND!! |E|={tot_err}, M={len(s_ix)}, |w=1|={len(w1_ix)}, sub_t={sub_t} ({time.time()-t0:.2f}s) ***", flush=True)
                            found["stump"] = dict(q1=list(q1m), q2=list(st_tuple), E=tot_err, M=len(s_ix), w1=len(w1_ix))
                if "rank1" in found:
                    break
            if "rank1" in found or ("stump" in found and l0_idx >= 5):
                break
        if "rank1" in found or ("stump" in found and l0_idx >= 5):
            break

    # Save unscale_29.json!
    p9_res = try_rank1_q2(X[:63], (k_route[:63] != 9).astype(np.uint8), rng, n_trials=20000)
    assert p9_res is not None
    p9_masks = [p9_res[1], p9_res[0], p9_res[2]]
    p9_anf = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
    out = dict(p9_29_masks=p9_masks, p9_29=p9_anf[1], elapsed=round(time.time() - t0, 2))
    if "stump" in found:
        out["POST_Q1_29"] = found["stump"]["q1"]
        out["POST_Q2_STUMP_29"] = found["stump"]["q2"]
        out["stump_meta"] = {k: v for k, v in found["stump"].items() if k not in ("q1", "q2")}
    if "rank1" in found:
        out["RANK1_Q1_29"] = found["rank1"]["q1"]
        out["RANK1_Q2_29"] = found["rank1"]["q2"]
        out["rank1_meta"] = {k: v for k, v in found["rank1"].items() if k not in ("q1", "q2")}
    (OUT / "unscale_29.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.2f}s! Found: {list(found.keys())}", flush=True)

if __name__ == "__main__":
    codesign_unscale29()
