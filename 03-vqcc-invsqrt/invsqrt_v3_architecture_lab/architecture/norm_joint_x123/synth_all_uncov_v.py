# SPDX-License-Identifier: Apache-2.0
"""EXACT ZERO-ERROR ALL-UNCOV-V SYNTHESIZER FOR:
  1. FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!): Exact Rank-1 PRE_FI + Rank-1 PRE_EIGHT + Rank-1 PRE_NINE on X28!
  2. END.class 9.50 -> 9.00 T (-0.50 T!!): Exact Rank-2 Q2 (Q2-first <= 42 surv) + Exact Rank-1 Q1 via ALL-UNCOV-V!

KEY ALGORITHMIC BREAKTHROUGH (ALL-UNCOV-V):
  Given pos_ix (size np) and neg_ix (size nn <= ~48) in D dims (D=29 or 31):
  Step A: Generate rich pool of affine forms U with small weight wp <= 14 on pos_ix AND large weight wn on neg_ix
          (so uncov_n = {neg : U == 0} has size <= D - wp - 2!!).
  Step B: Directly solve V == 0 on su (= {pos : U == 1}) AND V == 1 on ALL uncov_n!!
          Every single V in this (D - wp - |uncov_n|)-dim nullspace GUARANTEES (U | V) == 1 on 100% of neg_ix!!
  Step C: Search V's nullspace (and extra zeros on pos) to minimize total La constraints:
            n_la = |su| + |sv| + |uncov_n(U)| + |uncov_n(V)|,
          and whenever n_la <= D + 2, solve La linearly -> EXACT 0-ERROR RANK-1 SEPARATION!!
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

from numeric import M
from exception import adjust_pre_div2
from folded import correction
from scale import low_carries
from rare import cols
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo

def solve_exact_r1_all_uncov_v(X, pos_ix, neg_ix, rng, n_u=4000, verbose=False):
    """Exact 0-error Rank-1 f = L0 ^ (La & Lb) with f==1 on ALL pos_ix and f==0 on ALL neg_ix!
    Uses ALL-UNCOV-V direct exact solving (forces V==1 on 100% of uncovered negatives!).
    """
    D = X.shape[1]
    X_pos = X[pos_ix]; X_neg = X[neg_ix]
    np_ = len(pos_ix); nn_ = len(neg_ix)
    Xp_c = [eo._pack(X_pos[:, j]) for j in range(D)]
    Xn_c = [eo._pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << nn_) - 1

    # Pool of U minimizing (wp + (nn_ - wn)) = exact number of constraints U imposes on V and La!
    pool = []
    seen = set()
    for t in range(n_u):
        # Mix pure-pos subsamples (small wp) and pos+neg subsamples (small wp + small uncov_n)!
        if t % 2 == 0:
            tz = min(np_ - 1, D - 4 + (t % 3) - 1)
            sub = rng.sample(range(np_), tz)
            sol, nulls = eo._solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
        else:
            # Force 0 on ~18 pos and 1 on ~8 neg directly!
            n_p_f = min(np_ - 1, D - 10)
            n_n_f = min(nn_, 6)
            sp = rng.sample(range(np_), n_p_f)
            sn = rng.sample(range(nn_), n_n_f)
            Xm = np.vstack([X_pos[sp], X_neg[sn]])
            ym = np.array([0] * n_p_f + [1] * n_n_f, dtype=np.uint8)
            sol, nulls = eo._solve_with_null(Xm, ym)
        if sol is None or not nulls:
            continue
        k = len(nulls)
        base_p = base_n = 0
        m = sol
        while m:
            lsb = m & -m; idx = lsb.bit_length() - 1
            base_p ^= Xp_c[idx]; base_n ^= Xn_c[idx]; m ^= lsb
        np_v, nn_v = [], []
        for nm in nulls:
            vp = vn = 0; m = nm
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                vp ^= Xp_c[idx]; vn ^= Xn_c[idx]; m ^= lsb
            np_v.append(vp); nn_v.append(vn)
        best = None
        lim = (1 << k) if k <= 7 else 64
        for i in range(lim):
            cm = i if k <= 7 else rng.getrandbits(k)
            um = sol; vp = base_p; vn = base_n
            for j in range(k):
                if (cm >> j) & 1: um ^= nulls[j]; vp ^= np_v[j]; vn ^= nn_v[j]
            if um <= 1: continue
            wp = vp.bit_count(); unc = nn_ - vn.bit_count()
            if wp == 0 and unc == 0:
                return (int(um ^ 1), 0, 0)
            cost = wp + unc
            if best is None or cost < best[0]:
                best = (cost, wp, unc, um, vp, vn)
        if best and best[0] <= D - 1 and best[3] not in seen:
            seen.add(best[3])
            pool.append(best)

    pool.sort(key=lambda r: r[0])
    if verbose and pool:
        print(f"    [all_uncov_v] pool={len(pool)}, best (wp+unc)={[ (r[0],r[1],r[2]) for r in pool[:5] ]}", flush=True)

    # For each top U (small wp + unc <= D - 1), force V=0 on su AND V=1 on ALL uncov_n!!
    best_gap = 99
    for cost, wp1, unc1, u_m, vp1, vn1 in pool[:400]:
        su = [k for k in range(np_) if (vp1 >> k) & 1]
        not_su = [k for k in range(np_) if not ((vp1 >> k) & 1)]
        unc_n = [k for k in range(nn_) if not ((vn1 >> k) & 1)]
        # Exact capacity left for extra zeros on pos (or ones on neg)!
        rem = D - 1 - len(su) - len(unc_n)
        if rem < 0:
            continue
        for trial in range(18):
            # Force extra zeros on pos (shrinking wp2!) and/or extra 1s on cov_n (shrinking unc2!)
            extra = max(0, rem - 4)
            z_p = su + (rng.sample(not_su, min(len(not_su), extra)) if extra > 0 else [])
            Xm = np.vstack([X_pos[z_p], X_neg[unc_n]]) if (z_p and unc_n) else (X_pos[z_p] if z_p else X_neg[unc_n])
            ym = np.array([0] * len(z_p) + [1] * len(unc_n), dtype=np.uint8)
            sv, nv = eo._solve_with_null(Xm, ym)
            if sv is None: continue
            kv = len(nv)
            bp = bn = 0; m = sv
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                bp ^= Xp_c[idx]; bn ^= Xn_c[idx]; m ^= lsb
            vp_l, vn_l = [], []
            for nm in nv:
                vp = vn = 0; m = nm
                while m:
                    lsb = m & -m; idx = lsb.bit_length() - 1
                    vp ^= Xp_c[idx]; vn ^= Xn_c[idx]; m ^= lsb
                vp_l.append(vp); vn_l.append(vn)
            lim = (1 << kv) if kv <= 6 else 48
            for step in range(lim):
                cm = step if kv <= 6 else rng.getrandbits(kv)
                v_m = sv; vp2 = bp; vn2 = bn
                for bi in range(kv):
                    if (cm >> bi) & 1: v_m ^= nv[bi]; vp2 ^= vp_l[bi]; vn2 ^= vn_l[bi]
                if v_m <= 1: continue
                assert (vp1 & vp2) == 0 and ((vn1 | vn2) == all_n)
                wp2 = vp2.bit_count(); unc2 = nn_ - vn2.bit_count()
                # Total constraints on La = wp1 + wp2 + unc1 + unc2 (only where exactly one of vn1,vn2 is 0!)
                n_la = wp1 + wp2 + unc1 + unc2
                if n_la - D < best_gap:
                    best_gap = n_la - D
                if n_la > D + 2:
                    continue
                # Solve La linearly!
                rX, ry = [], []
                for k in range(np_):
                    if (vp1 >> k) & 1: rX.append(X_pos[k]); ry.append(1)
                    elif (vp2 >> k) & 1: rX.append(X_pos[k]); ry.append(0)
                for k in range(nn_):
                    b1 = (vn1 >> k) & 1; b2 = (vn2 >> k) & 1
                    if b1 == 0 and b2 == 1: rX.append(X_neg[k]); ry.append(1)
                    elif b1 == 1 and b2 == 0: rX.append(X_neg[k]); ry.append(0)
                sol_la, _ = eo._solve_with_null(np.array(rX, dtype=np.uint8), np.array(ry, dtype=np.uint8))
                if sol_la is not None:
                    l0_m = u_m ^ 1
                    lb_m = l0_m ^ (v_m ^ 1)
                    got_p = eo._eval_mask(X_pos, l0_m) ^ (eo._eval_mask(X_pos, sol_la) & eo._eval_mask(X_pos, lb_m))
                    got_n = eo._eval_mask(X_neg, l0_m) ^ (eo._eval_mask(X_neg, sol_la) & eo._eval_mask(X_neg, lb_m))
                    assert np.all(got_p == 1) and np.all(got_n == 0)
                    return (int(l0_m), int(sol_la), int(lb_m))
    if verbose:
        print(f"    [all_uncov_v] no hit (min n_la - D = {best_gap})", flush=True)
    return None

def main():
    t0 = time.time()
    # =========================================================================
    # ATTACK A: FOLD_K rev 9.00 -> 8.00 T (-1.00 T!!) ON EXISTING SMALL_N_8!
    # =========================================================================
    print("=== ATTACK A: EXACT 8.00-T FOLD_K (-1.00 T!!) via ALL-UNCOV-V ===", flush=True)
    x255 = np.arange(1, 256, dtype=np.int64)
    k_r, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    k8_ix = np.flatnonzero(k_orig == 8)
    k9_ix = np.flatnonzero(k_orig == 9)
    k7_ix = np.flatnonzero(k_orig == 7)

    # First collect top P8s on X28 (k8 vs k7) across 5 seeds -> get s7 <= 35!!
    p8_pool = []
    seen_p8 = set()
    for sd in (1, 2, 3, 4, 5):
        rng = random.Random(1000 + sd)
        sub_ix = np.concatenate([k8_ix, k7_ix])
        y8_sub = (k_orig[sub_ix] == 8).astype(np.uint8)
        bp8 = eo._search_dual_q1(X28[sub_ix], y8_sub, rng, n_u=2200)
        for s7, l0, la, lb in bp8[:5]:
            if (l0, la, lb) not in seen_p8:
                seen_p8.add((l0, la, lb))
                p8_pool.append((s7, l0, la, lb))
        print(f"  [P8 sd={sd}] top3 surv7 = {[r[0] for r in bp8[:3]]} ({time.time()-t0:.1f}s)", flush=True)
    p8_pool.sort(key=lambda r: r[0])
    print(f"  Best P8 surv7 across 5 seeds: {[r[0] for r in p8_pool[:10]]}", flush=True)

    # For each top P8 (s7 <= 38 -> |k9 U bad7| <= 50!), run ALL-UNCOV-V for FI (and also reversed polarity!)
    hit_foldk = None
    for idx, (s7, p8_l0, p8_la, p8_lb) in enumerate(p8_pool[:12]):
        p8_v = eo._eval_mask(X28, p8_l0) ^ (eo._eval_mask(X28, p8_la) & eo._eval_mask(X28, p8_lb))
        bad7 = k7_ix[p8_v[k7_ix] == 1]
        neg_fi = np.concatenate([k9_ix, bad7])  # 12 + s7 <= 50!
        print(f"  Testing P8#{idx} (s7={s7}, |neg_fi|={len(neg_fi)})...", flush=True)
        # Try BOTH polarities: (pos=k8, neg=neg_fi) AND flipped (pos=neg_fi, neg=k8)!!
        # WAIT: |neg_fi| = 47 < |k8| = 51 -> FLIPPED HAS SMALLER POS (47 vs 51)!!
        res_f = solve_exact_r1_all_uncov_v(X28, neg_fi, k8_ix, random.Random(2000 + idx), n_u=4500, verbose=True)
        if res_f is not None:
            fi_l0, fi_la, fi_lb = res_f[0] ^ 1, res_f[1], res_f[2]
        else:
            res_d = solve_exact_r1_all_uncov_v(X28, k8_ix, neg_fi, random.Random(3000 + idx), n_u=4500, verbose=True)
            fi_l0, fi_la, fi_lb = res_d if res_d is not None else (None, None, None)
        if fi_l0 is not None:
            fi_v = eo._eval_mask(X28, fi_l0) ^ (eo._eval_mask(X28, fi_la) & eo._eval_mask(X28, fi_lb))
            assert np.all(fi_v[k8_ix] == 1) and np.all(fi_v[k9_ix] == 0)
            assert np.all((fi_v[k7_ix] & p8_v[k7_ix]) == 0)
            # Now solve Rank-1 P9 on k9 (12 rows!) vs {k7 : fi == 0}!
            rem7 = k7_ix[fi_v[k7_ix] == 0]
            res_p9 = solve_exact_r1_all_uncov_v(X28, k9_ix, rem7, random.Random(999), n_u=3000, verbose=True)
            if res_p9 is None:
                # Try standard Dual-(U,V) for 12 pos vs rem7!
                bp9 = eo._search_dual_q1(X28[np.concatenate([k9_ix, rem7])],
                                         np.array([1]*len(k9_ix) + [0]*len(rem7), dtype=np.uint8),
                                         random.Random(999), n_u=2500)
                if bp9 and bp9[0][0] == 0:
                    res_p9 = (int(bp9[0][1]), int(bp9[0][2]), int(bp9[0][3]))
            print(f"\n  *** JACKPOT!! 8.00-T FOLD_K (-1.00 T!!) FOUND (P8 s7={s7}, P9={res_p9 is not None})!! ***", flush=True)
            if res_p9 is not None:
                sol = dict(
                    fi_masks=(int(fi_l0), int(fi_la), int(fi_lb)),
                    pre_eight_masks=(int(p8_l0), int(p8_la), int(p8_lb)),
                    pre_nine_masks=res_p9,
                    p8_surv7=int(s7),
                    rem7_for_p9=int(len(rem7)),
                )
                Path("architecture/norm_joint_x123/foldk_8t_verified.json").write_text(json.dumps(sol, indent=2) + "\n")
                print("  *** SAVED VERIFIED 8.00-T FOLD_K TO foldk_8t_verified.json!! ***", flush=True)
                hit_foldk = sol
                break

    # =========================================================================
    # ATTACK B: END.class 9.50 -> 9.00 T (-0.50 T!!) via Q2-FIRST + ALL-UNCOV-V!
    # =========================================================================
    print(f"\n=== ATTACK B: EXACT 9.00-T END.class (-0.50 T!!) via Q2-FIRST + ALL-UNCOV-V ({time.time()-t0:.1f}s) ===", flush=True)
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    corr = correction()
    u = 2 * P + corr[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q_in, u, k_r, taps=taps)
    post = cols(y, 25) + cols(v_arr, 3) + cols(r, 2)
    X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])
    yk8 = (k_orig >= 8).astype(np.uint8)

    from synth_end_q2first_9t import find_best_q2_rank2_first
    best_q2s = find_best_q2_rank2_first(X_post, yk8, random.Random(777), n_p1=2000, n_a2=800)
    print(f"  Q2-first top 8 neg_surv = {[r[0] for r in best_q2s[:8]]} ({time.time()-t0:.1f}s)", flush=True)
    pos63 = np.flatnonzero(yk8 == 1)
    neg192 = np.flatnonzero(yk8 == 0)
    for idx, (surv, l0_m, a1_m, b1_m, a2_m, b2_m) in enumerate(best_q2s[:10]):
        q2_v = (
            eo._eval_mask(X_post, l0_m)
            ^ (eo._eval_mask(X_post, a1_m) & eo._eval_mask(X_post, b1_m))
            ^ (eo._eval_mask(X_post, a2_m) & eo._eval_mask(X_post, b2_m))
        )
        bad_n = neg192[q2_v[neg192] == 1]
        print(f"  Testing Q2#{idx} (surv={len(bad_n)}, |pos|=63)...", flush=True)
        # FLIPPED polarity: pos=bad_n (42..45 rows!!), neg=pos63 (63 rows)!!
        res_q1 = solve_exact_r1_all_uncov_v(X_post, bad_n, pos63, random.Random(8000 + idx), n_u=4500, verbose=True)
        if res_q1 is not None:
            q1_l0, q1_la, q1_lb = res_q1[0] ^ 1, res_q1[1], res_q1[2]
            masks = dict(
                n_bits=30,
                q1_masks=(int(q1_l0), int(q1_la), int(q1_lb)),
                q2_kind="rank2",
                q2_masks=(int(l0_m), int(a1_m), int(b1_m), int(a2_m), int(b2_m)),
                p9=cfg["unscale_masks"]["p9"],
                q1_neg_surv=int(np.sum((eo._eval_mask(X_post, q1_l0) ^ (eo._eval_mask(X_post, q1_la) & eo._eval_mask(X_post, q1_lb)))[neg192])),
            )
            assert eo.verify_unscale_masks(masks, taps=taps)
            Path("architecture/norm_joint_x123/end_rank2_9t_verified.json").write_text(json.dumps(masks, indent=2) + "\n")
            print("\n  *** JACKPOT!! VERIFIED 9.00-T ZERO-CCZ Rank-2 END.class (-0.50 T!!) SAVED!! ***", flush=True)
            break

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
