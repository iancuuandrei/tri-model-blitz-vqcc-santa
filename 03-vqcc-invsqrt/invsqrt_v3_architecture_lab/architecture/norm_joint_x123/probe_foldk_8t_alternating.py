# SPDX-License-Identifier: Apache-2.0
"""ALTERNATING (P8 <-> FI) EXACT 8.00-T FOLD_K (-1.00 T!!) SYNTHESIZER!
Instead of solving FI blindly and hoping P8 kills all survivors, alternate:
  Step 1: Solve Rank-1 P8 on X28 (1 on all k=8, 0 on max k=7 -> leaves <= 35 S_bad rows!).
  Step 2: Solve Rank-1 FI on X28 (1 on all k=8, 0 on all k=9 AND 0 on max of S_bad!).
  Step 3: If err = {k=7 : FI==1 and P8==1} has size <= 5, re-solve P8 forcing P8=0 on err (and all {k=7 : FI==1})!
  Repeat! As soon as |err| == 0, solve Rank-1 P9 on {k=9} vs {k=7 : FI==0} (trivial!) -> VERIFIED 8.00-T FOLD_K!!
Tests BOTH existing SMALL_N_8 (51 k=8, 12 k=9) AND SMALL_N_9=(4194303, 1254598, 2446327) (48 k=8, 15 k=9)!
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
from scale import low_carries
from rare import cols
import endpoint_opt as eo

def dual_r1_with_mustkill(X, pos_ix, must_neg_ix, soft_neg_ix, rng, n_u=2400):
    """Find Rank-1 f = L0 ^ (La & Lb) such that:
       - f == 1 on ALL pos_ix
       - f == 0 on ALL must_neg_ix (hard constraint!)
       - minimizes |{i in soft_neg_ix : f == 1}| (soft constraint!)
    """
    D = X.shape[1]
    X_pos = X[pos_ix]; X_m = X[must_neg_ix]; X_s = X[soft_neg_ix]
    np_ = len(pos_ix); nm_ = len(must_neg_ix); ns_ = len(soft_neg_ix)
    Xp_c = [eo._pack(X_pos[:, j]) for j in range(D)]
    Xm_c = [eo._pack(X_m[:, j]) for j in range(D)] if nm_ else [0] * D
    Xs_c = [eo._pack(X_s[:, j]) for j in range(D)] if ns_ else [0] * D
    all_m = (1 << nm_) - 1
    all_s = (1 << ns_) - 1

    pool = []
    seen = set()
    for t in range(n_u):
        tz = min(np_ - 1, D - 4 + (t % 3) - 1)
        sub = rng.sample(range(np_), tz)
        _, nulls = eo._solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
        if not nulls: continue
        k = len(nulls)
        best = None
        lim = (1 << k) if k <= 8 else 64
        for i in range(1, lim):
            cm = i if k <= 8 else rng.randrange(1, 1 << k)
            um = 0
            for j in range(k):
                if (cm >> j) & 1: um ^= nulls[j]
            if um <= 1: continue
            vp = vm = vs = 0
            m = um
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                vp ^= Xp_c[idx]; vm ^= Xm_c[idx]; vs ^= Xs_c[idx]
                m ^= lsb
            wp = vp.bit_count(); wm = vm.bit_count(); ws = vs.bit_count()
            score = 8 * wm + 2 * ws - 5 * wp
            if best is None or score > best[0]:
                best = (score, um, vp, vm, vs, wp, wm, ws)
        if best is None: continue
        _, um, vp, vm, vs, wp, wm, ws = best
        if wp > 22 or wp == 0 or um in seen: continue
        seen.add(um)
        pool.append((wp, wm, ws, um, vp, vm, vs))

    pool.sort(key=lambda r: 8 * r[1] + 2 * r[2] - 4 * r[0], reverse=True)
    top_pool = pool[:380]
    best_out = []

    def try_pair(wp1, u_m, vp1, vm1, vs1, wp2, v_m, vp2, vm2, vs2):
        if (vp1 & vp2) != 0 or ((vm1 | vm2) != all_m):
            return
        if wp1 + wp2 > D + 4:
            return
        if len(best_out) >= 24 and ns_ - (vs1 | vs2).bit_count() >= best_out[-1][0]:
            return
        rX, ry = [], []
        for k in range(np_):
            if (vp1 >> k) & 1: rX.append(X_pos[k]); ry.append(1)
            elif (vp2 >> k) & 1: rX.append(X_pos[k]); ry.append(0)
        for k in range(nm_):
            b1 = (vm1 >> k) & 1; b2 = (vm2 >> k) & 1
            if b1 == 0 and b2 == 1: rX.append(X_m[k]); ry.append(1)
            elif b1 == 1 and b2 == 0: rX.append(X_m[k]); ry.append(0)
        if len(rX) > D + 4:
            return
        sol_la, nulls_la = eo._solve_with_null(np.array(rX, dtype=np.uint8), np.array(ry, dtype=np.uint8))
        if sol_la is None:
            return
        k = len(nulls_la)
        base_la = 0
        m = sol_la
        while m:
            lsb = m & -m; base_la ^= Xs_c[lsb.bit_length() - 1]; m ^= lsb
        n_vecs = []
        for nm in nulls_la:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= Xs_c[lsb.bit_length() - 1]; m ^= lsb
            n_vecs.append(vv)
        best_kills = -1; best_lam = sol_la
        lim = (1 << k) if k <= 8 else 128
        for s2 in range(lim):
            cm2 = s2 if k <= 8 else rng.getrandbits(k)
            vla = base_la; lam = sol_la
            for bi in range(k):
                if (cm2 >> bi) & 1: vla ^= n_vecs[bi]; lam ^= nulls_la[bi]
            kills = (((all_s ^ vla) & vs1) | (vla & vs2)).bit_count()
            if kills > best_kills:
                best_kills = kills; best_lam = lam
        surv = ns_ - best_kills
        if len(best_out) < 24 or surv < best_out[-1][0]:
            l0_m = u_m ^ 1
            lb_m = l0_m ^ (v_m ^ 1)
            best_out.append((surv, l0_m, best_lam, lb_m))
            best_out.sort(key=lambda r: r[0])
            del best_out[24:]

    for i in range(len(top_pool)):
        wp1, wm1, ws1, u_m, vp1, vm1, vs1 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, wm2, ws2, v_m, vp2, vm2, vs2 = top_pool[j]
            try_pair(wp1, u_m, vp1, vm1, vs1, wp2, v_m, vp2, vm2, vs2)
            if best_out and best_out[0][0] == 0:
                return best_out

    for i in range(min(120, len(top_pool))):
        wp1, wm1, ws1, u_m, vp1, vm1, vs1 = top_pool[i]
        su = [k for k in range(np_) if (vp1 >> k) & 1]
        not_su = [k for k in range(np_) if not ((vp1 >> k) & 1)]
        uncov_m = [k for k in range(nm_) if not ((vm1 >> k) & 1)]
        # Also sample some uncov soft negatives to kill!
        uncov_s = [k for k in range(ns_) if not ((vs1 >> k) & 1)]
        for _ in range(28):
            rem_cap = D - 4 - len(su) - len(uncov_m)
            if rem_cap < 0: break
            # Split rem_cap between extra zeros on pos and 1s on uncov_s!
            n_s_add = min(len(uncov_s), max(0, rem_cap // 2))
            n_p_add = min(len(not_su), max(0, rem_cap - n_s_add))
            z_pos = su + (rng.sample(not_su, n_p_add) if n_p_add else [])
            o_soft = rng.sample(uncov_s, n_s_add) if n_s_add else []
            parts_X = []
            parts_y = []
            if z_pos: parts_X.append(X_pos[z_pos]); parts_y.extend([0] * len(z_pos))
            if uncov_m: parts_X.append(X_m[uncov_m]); parts_y.extend([1] * len(uncov_m))
            if o_soft: parts_X.append(X_s[o_soft]); parts_y.extend([1] * len(o_soft))
            if not parts_X: continue
            sol_v, nulls_v = eo._solve_with_null(np.vstack(parts_X), np.array(parts_y, dtype=np.uint8))
            if sol_v is None: continue
            kv = len(nulls_v)
            for step in range(min(1 << kv, 24)):
                cm = step if kv <= 5 else rng.getrandbits(kv)
                v_m = sol_v
                for bi in range(kv):
                    if (cm >> bi) & 1: v_m ^= nulls_v[bi]
                if v_m <= 1: continue
                vp2 = vm2 = vs2 = 0
                m = v_m
                while m:
                    lsb = m & -m; idx = lsb.bit_length() - 1
                    vp2 ^= Xp_c[idx]; vm2 ^= Xm_c[idx]; vs2 ^= Xs_c[idx]
                    m ^= lsb
                if vp2.bit_count() > 0:
                    try_pair(wp1, u_m, vp1, vm1, vs1, vp2.bit_count(), v_m, vp2, vm2, vs2)
                    if best_out and best_out[0][0] == 0:
                        return best_out
    return best_out

def run_alternating(X28, k_orig, label="", seeds=(1, 2, 3)):
    k8_ix = np.flatnonzero(k_orig == 8)
    k9_ix = np.flatnonzero(k_orig == 9)
    k7_ix = np.flatnonzero(k_orig == 7)
    print(f"\n=== ALTERNATING (P8 <-> FI) on {label} (|k8|={len(k8_ix)}, |k9|={len(k9_ix)}, |k7|={len(k7_ix)}) ===", flush=True)
    for sd in seeds:
        rng = random.Random(202600 + sd)
        # Step 1: P8 first (0 must-kills, 192 soft-kills on k7)!
        p8_list = dual_r1_with_mustkill(X28, k8_ix, np.array([], dtype=np.int64), k7_ix, rng, n_u=2200)
        print(f"  [sd={sd}] Step 1 P8 top5 surv7 = {[r[0] for r in p8_list[:5]]}", flush=True)
        for p_i, (s_p8, p8_l0, p8_la, p8_lb) in enumerate(p8_list[:6]):
            p8_v = eo._eval_mask(X28, p8_l0) ^ (eo._eval_mask(X28, p8_la) & eo._eval_mask(X28, p8_lb))
            bad7 = k7_ix[p8_v[k7_ix] == 1]
            # Step 2: FI must kill k9_ix (12/15 rows) and soft-kill bad7 (~38 rows)!
            fi_list = dual_r1_with_mustkill(X28, k8_ix, k9_ix, bad7, rng, n_u=2200)
            if not fi_list: continue
            s_fi, fi_l0, fi_la, fi_lb = fi_list[0]
            print(f"    P8#{p_i}(s7={s_p8}) -> FI min_err={s_fi} (top3={[r[0] for r in fi_list[:3]]})", flush=True)
            if s_fi == 0:
                fi_v = eo._eval_mask(X28, fi_l0) ^ (eo._eval_mask(X28, fi_la) & eo._eval_mask(X28, fi_lb))
                assert np.all(fi_v[k8_ix] == 1) and np.all(fi_v[k9_ix] == 0)
                assert np.all((fi_v[k7_ix] & p8_v[k7_ix]) == 0)
                # Solve Rank-1 P9 on k9_ix vs {k7 : fi == 0}!
                rem7 = k7_ix[fi_v[k7_ix] == 0]
                p9_list = dual_r1_with_mustkill(X28, k9_ix, np.array([], dtype=np.int64), rem7, rng, n_u=2000)
                s_p9 = p9_list[0][0] if p9_list else 99
                print(f"    *** JACKPOT 8.00-T FOLD_K (-1.00 T!!) [{label} sd={sd}] P9 err={s_p9} (|rem7|={len(rem7)})!! ***", flush=True)
                if s_p9 == 0:
                    _, p9_l0, p9_la, p9_lb = p9_list[0]
                    sol = dict(
                        label=label,
                        fi_masks=(int(fi_l0), int(fi_la), int(fi_lb)),
                        pre_eight_masks=(int(p8_l0), int(p8_la), int(p8_lb)),
                        pre_nine_masks=(int(p9_l0), int(p9_la), int(p9_lb)),
                    )
                    Path(f"architecture/norm_joint_x123/foldk_8t_{label}.json").write_text(json.dumps(sol, indent=2) + "\n")
                    print(f"    *** SAVED VERIFIED 8.00-T FOLD_K TO foldk_8t_{label}.json!! ***", flush=True)
                    return sol
            elif s_fi <= 4:
                # Step 3: Alternate! Fix FI, re-solve P8 with err as MUST-KILL and {k7 : FI==1} as soft-kill!!
                fi_v = eo._eval_mask(X28, fi_l0) ^ (eo._eval_mask(X28, fi_la) & eo._eval_mask(X28, fi_lb))
                fi1_k7 = k7_ix[fi_v[k7_ix] == 1]
                err_k7 = k7_ix[(fi_v[k7_ix] == 1) & (p8_v[k7_ix] == 1)]
                rest_k7 = np.setdiff1d(fi1_k7, err_k7)
                p8_alt = dual_r1_with_mustkill(X28, k8_ix, err_k7, rest_k7, rng, n_u=2200)
                if p8_alt:
                    print(f"      -> ALT step (|fi1_k7|={len(fi1_k7)}, must={len(err_k7)}): min_err={p8_alt[0][0]}", flush=True)
                    if p8_alt[0][0] == 0:
                        _, a_l0, a_la, a_lb = p8_alt[0]
                        rem7 = k7_ix[fi_v[k7_ix] == 0]
                        p9_list = dual_r1_with_mustkill(X28, k9_ix, np.array([], dtype=np.int64), rem7, rng, n_u=2000)
                        if p9_list and p9_list[0][0] == 0:
                            _, p9_l0, p9_la, p9_lb = p9_list[0]
                            sol = dict(
                                label=label,
                                fi_masks=(int(fi_l0), int(fi_la), int(fi_lb)),
                                pre_eight_masks=(int(a_l0), int(a_la), int(a_lb)),
                                pre_nine_masks=(int(p9_l0), int(p9_la), int(p9_lb)),
                            )
                            Path(f"architecture/norm_joint_x123/foldk_8t_{label}.json").write_text(json.dumps(sol, indent=2) + "\n")
                            print(f"    *** JACKPOT VIA ALT!! SAVED VERIFIED 8.00-T FOLD_K TO foldk_8t_{label}.json!! ***", flush=True)
                            return sol
    return None

def main():
    t0 = time.time()
    x255 = np.arange(1, 256, dtype=np.int64)
    # 1. Existing SMALL_N_8
    k_r, q_in, _, D_in, k_orig = adjust_pre_div2(x255)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28_8 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    sol8 = run_alternating(X28_8, k_orig, label="SMALL_N_8", seeds=(1, 2))

    # 2. SMALL_N_9 = (4194303, 1254598, 2446327)
    if sol8 is None:
        sn9 = (4194303, 1254598, 2446327)
        k_base, _, q_base, dr_base = M.norm_root(x255)
        _, _, q3, dr3 = M.norm_root(np.array(sn9, dtype=np.int64))
        q_base[:3] = q3; dr_base[:3] = dr3; k_base[:3] = 9
        s_all, _ = M.div1(q_base, dr_base)
        D9 = M.div2_dividend(s_all, np.zeros_like(x255)) ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_base - 7)]
        v9 = q_base - 128
        pre9 = cols(D9 & ((1 << 18) - 1), 18) + cols(v9, 7)
        pre9 += low_carries(pre9)
        X28_9 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre9])
        run_alternating(X28_9, k_base, label="SMALL_N_9", seeds=(1, 2))

    print(f"\nTotal elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
