# SPDX-License-Identifier: Apache-2.0
"""INSTANT -1.00 T (or -2.00 T!) FOLD_K ATTACK:
Search for Rank-1 PRE_FI on X26 (or X28!) that minimizes |{k=7 : fi == 1}| (NOT fi == 0!),
so that:
  1. PRE_EIGHT (separating 51 k=8 rows from {k=7 : fi == 1}) becomes RANK-1 (2.00 T instead of 3.00 T, -1.00 T!!)
  2. PRE_NINE (separating 12 k=9 rows from {k=7 : fi == 0}) stays RANK-1 (2.00 T) — or even AFFINE (1.00 T -> 7.00 T total, -2.00 T!!)!
  3. ALSO check if PRE_FI can use X27 or X28 (using all 3 carries c2, c3, c4) — check free wires at classify()!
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
import endpoint_opt as eo

def search_fi_min_k7_hi1(X, k_orig, rng, n_u=2400):
    """Find Rank-1 fi = L0 ^ (La & Lb) such that:
       - fi == 1 on ALL 51 k=8 rows (positives!)
       - fi == 0 on ALL 12 k=9 rows (MUST-KILL negatives!)
       - minimizes |{k=7 : fi == 1}| (soft negatives!)
    Uses Dual-(U, V) on pos = k8 (51 rows), forcing (U & V) == 0 on k8 AND (U | V) == 1 on k9!
    Wait: fi = 1 ^ (U & V) is 1 iff U==0 or V==0!
    Wait: for fi = L0 ^ (La & Lb):
      To be 0 on k9 (12 rows) and 0 on as many k7 as possible, while 1 on ALL 51 k8 rows:
      Notice dual: `g = ~fi` is 0 on k8 (51 rows), 1 on k9 (12 rows), and 1 on as many k7 as possible!
      Or directly: `fi = A & B` (NO L0!) is 1 on k8 iff A=1 AND B=1 on k8!
      Wait: 51 rows > 29 dims -> A=1 on 51 rows only has A=1!
      So we MUST use general rank-1 `fi = L0 ^ (La & Lb) = (1 ^ U) ^ (La & (U ^ V))` where:
        - On k8 (51 rows): U=0 where La=0, V=0 where La=1 (so fi = 1 on all 51 k8 rows!)
        - On k9 (12 rows): MUST have fi == 0 -> whenever La=0 we need U=1; whenever La=1 we need V=1!
        - On k7 (192 rows): maximize kills ((~La & U) | (La & V))!
    """
    pos_ix = np.flatnonzero(k_orig == 8)   # 51 rows
    k9_ix = np.flatnonzero(k_orig == 9)    # 12 rows (MUST ALL BE KILLED!)
    k7_ix = np.flatnonzero(k_orig == 7)    # 192 rows (maximize kills!)
    D = X.shape[1]
    X_pos = X[pos_ix]; X_k9 = X[k9_ix]; X_k7 = X[k7_ix]
    n_pos = len(pos_ix); n_k9 = len(k9_ix); n_k7 = len(k7_ix)

    Xp_cols = [eo._pack(X_pos[:, j]) for j in range(D)]
    X9_cols = [eo._pack(X_k9[:, j]) for j in range(D)]
    X7_cols = [eo._pack(X_k7[:, j]) for j in range(D)]
    all_9 = (1 << n_k9) - 1
    all_7 = (1 << n_k7) - 1

    # Step 1: Collect affine forms U with small weight on k8 (wp <= 20) and large weight on k9 + k7!
    pool = []
    seen = set()
    for t in range(n_u):
        tz = min(n_pos - 1, D - 4 + (t % 3) - 1)
        sub = rng.sample(range(n_pos), tz)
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
            vp = v9 = v7 = 0
            m = um
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                vp ^= Xp_cols[idx]; v9 ^= X9_cols[idx]; v7 ^= X7_cols[idx]
                m ^= lsb
            wp = vp.bit_count(); w9 = v9.bit_count(); w7 = v7.bit_count()
            score = 8 * w9 + w7 - 5 * wp
            if best is None or score > best[0]:
                best = (score, um, vp, v9, v7, wp, w9, w7)
        if best is None: continue
        _, um, vp, v9, v7, wp, w9, w7 = best
        if wp > 22 or wp == 0 or um in seen: continue
        seen.add(um)
        pool.append((wp, w9, w7, um, vp, v9, v7))

    pool.sort(key=lambda r: 10 * r[1] + r[2] - 4 * r[0], reverse=True)
    top_pool = pool[:420]
    best_fi = []

    def try_pair(wp1, u_m, vp1, v91, v71, wp2, v_m, vp2, v92, v72):
        # Must cover ALL 12 k9 rows: (v91 | v92) == all_9!
        if (vp1 & vp2) != 0 or ((v91 | v92) != all_9):
            return
        if wp1 + wp2 > D + 4:
            return
        if len(best_fi) >= 32 and n_k7 - (v71 | v72).bit_count() >= best_fi[-1][0]:
            return
        # Constraints on La:
        #   - On k8: La == 1 where vp1==1 (so V=0 gives fi=1), La == 0 where vp2==1 (so U=0 gives fi=1)!
        #   - On k9: where v91==0 (must use V!), force La == 1; where v92==0 (must use U!), force La == 0!
        rows_X = []
        rows_y = []
        for k in range(n_pos):
            if (vp1 >> k) & 1: rows_X.append(X_pos[k]); rows_y.append(1)
            elif (vp2 >> k) & 1: rows_X.append(X_pos[k]); rows_y.append(0)
        for k in range(n_k9):
            b1 = (v91 >> k) & 1; b2 = (v92 >> k) & 1
            if b1 == 0 and b2 == 1: rows_X.append(X_k9[k]); rows_y.append(1)
            elif b1 == 1 and b2 == 0: rows_X.append(X_k9[k]); rows_y.append(0)
        if len(rows_X) > D + 4:
            return
        Xm = np.array(rows_X, dtype=np.uint8)
        ym = np.array(rows_y, dtype=np.uint8)
        sol_la, nulls_la = eo._solve_with_null(Xm, ym)
        if sol_la is None:
            return
        k = len(nulls_la)
        base_la = 0
        m = sol_la
        while m:
            lsb = m & -m; base_la ^= X7_cols[lsb.bit_length() - 1]; m ^= lsb
        n_vecs = []
        for nm in nulls_la:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= X7_cols[lsb.bit_length() - 1]; m ^= lsb
            n_vecs.append(vv)
        best_kills = -1; best_lam = sol_la
        lim = (1 << k) if k <= 8 else 128
        for s2 in range(lim):
            cm2 = s2 if k <= 8 else rng.getrandbits(k)
            vla = base_la; lam = sol_la
            for bi in range(k):
                if (cm2 >> bi) & 1: vla ^= n_vecs[bi]; lam ^= nulls_la[bi]
            kills = (((all_7 ^ vla) & v71) | (vla & v72)).bit_count()
            if kills > best_kills:
                best_kills = kills; best_lam = lam
        surv7 = n_k7 - best_kills
        if len(best_fi) < 32 or surv7 < best_fi[-1][0]:
            l0_m = u_m ^ 1
            lb_m = l0_m ^ (v_m ^ 1)
            best_fi.append((surv7, l0_m, best_lam, lb_m))
            best_fi.sort(key=lambda r: r[0])
            del best_fi[32:]

    for i in range(len(top_pool)):
        wp1, w91, w71, u_m, vp1, v91, v71 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, w92, w72, v_m, vp2, v92, v72 = top_pool[j]
            try_pair(wp1, u_m, vp1, v91, v71, wp2, v_m, vp2, v92, v72)

    # Directed partner search: for each top U, directly solve V = 1 on uncovered k9 AND V = 0 on vp1!
    for i in range(min(120, len(top_pool))):
        wp1, w91, w71, u_m, vp1, v91, v71 = top_pool[i]
        su = [k for k in range(n_pos) if (vp1 >> k) & 1]
        not_su = [k for k in range(n_pos) if not ((vp1 >> k) & 1)]
        uncov9 = [k for k in range(n_k9) if not ((v91 >> k) & 1)]
        for _ in range(30):
            extra = max(0, min(len(not_su), D - 4 - len(su) - len(uncov9)))
            z_pos = su + rng.sample(not_su, extra)
            Xm = np.vstack([X_pos[z_pos], X_k9[uncov9]]) if uncov9 else X_pos[z_pos]
            ym = np.array([0] * len(z_pos) + [1] * len(uncov9), dtype=np.uint8)
            sol_v, nulls_v = eo._solve_with_null(Xm, ym)
            if sol_v is None: continue
            kv = len(nulls_v)
            for step in range(min(1 << kv, 24)):
                cm = step if kv <= 5 else rng.getrandbits(kv)
                v_m = sol_v
                for bi in range(kv):
                    if (cm >> bi) & 1: v_m ^= nulls_v[bi]
                if v_m <= 1: continue
                vp2 = v92 = v72 = 0
                m = v_m
                while m:
                    lsb = m & -m; idx = lsb.bit_length() - 1
                    vp2 ^= Xp_cols[idx]; v92 ^= X9_cols[idx]; v72 ^= X7_cols[idx]
                    m ^= lsb
                wp2 = vp2.bit_count()
                if wp2 > 0:
                    try_pair(wp1, u_m, vp1, v91, v71, wp2, v_m, vp2, v92, v72)

    return best_fi

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    X27 = X28[:, :28]
    X26 = X28[:, :27]

    for label, X_fi in [("X26 (joint+c2)", X26), ("X27 (joint+c2,c3)", X27), ("X28 (joint+c2,c3,c4)", X28)]:
        rng = random.Random(20261230)
        best_fi = search_fi_min_k7_hi1(X_fi, k_orig, rng, n_u=2000)
        print(f"\n=== [{label}] Top 10 PRE_FI minimizing |k=7 : fi==1| ({time.time()-t0:.1f}s) ===", flush=True)
        print(f"  surv7_hi1 = {[r[0] for r in best_fi[:10]]}", flush=True)
        for rank_i, (surv7, l0_m, la_m, lb_m) in enumerate(best_fi[:16]):
            fi_v = eo._eval_mask(X_fi, l0_m) ^ (eo._eval_mask(X_fi, la_m) & eo._eval_mask(X_fi, lb_m))
            assert np.all(fi_v[k_orig == 8] == 1) and np.all(fi_v[k_orig == 9] == 0)
            ix_hi1 = np.flatnonzero(fi_v == 1)
            ix_hi0 = np.flatnonzero(fi_v == 0)
            y8 = (k_orig[ix_hi1] == 8).astype(np.uint8)
            y9 = (k_orig[ix_hi0] == 9).astype(np.uint8)
            # Test Rank-1 PRE_EIGHT on X26, X27, X28!
            r1_e8_27 = eo._try_rank1_q2(X27[ix_hi1], y8, rng, n_trials=600)
            r1_e8_28 = eo._try_rank1_q2(X28[ix_hi1], y8, rng, n_trials=600) if r1_e8_27 is None else r1_e8_27
            if r1_e8_27 is not None or r1_e8_28 is not None:
                # ALSO check Rank-1 PRE_NINE (or Affine PRE_NINE!) on X28[ix_hi0]!
                aff_p9 = eo._solve_with_null(X28[ix_hi0], y9)[0]
                r1_p9 = eo._try_rank1_q2(X28[ix_hi0], y9, rng, n_trials=600) if aff_p9 is None else ("AFFINE", aff_p9)
                print(f"  *** JACKPOT!! [{label}] #{rank_i} surv7_hi1={surv7} (|hi1|={len(ix_hi1)}, |hi0|={len(ix_hi0)}): "
                      f"PRE_EIGHT Rank-1 on {'X27' if r1_e8_27 else 'X28'}!! PRE_NINE={'AFFINE (7.00T!)' if aff_p9 is not None else ('Rank-1 (8.00T!)' if r1_p9 is not None else 'NONE')} ***", flush=True)
                print(f"      FI={l0_m, la_m, lb_m}")
                print(f"      PRE_EIGHT={r1_e8_27 or r1_e8_28}")
                print(f"      PRE_NINE={r1_p9}")
                if r1_p9 is not None:
                    break

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
