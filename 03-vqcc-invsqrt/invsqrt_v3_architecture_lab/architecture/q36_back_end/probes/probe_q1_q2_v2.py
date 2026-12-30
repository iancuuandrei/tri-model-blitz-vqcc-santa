# SPDX-License-Identifier: Apache-2.0
"""Push Q1 survivors on skip's 30-bit POST signals down to <= 118-122 using wn - 5*wp ISD pool,
then run Joint Rank-2 Q2 solver (93 DOF vs ~118-122 rows!) to cut END.class 9.50 -> 9.00 T (-0.50 T, 0 CCZ!)."""
import os, sys, time, json, random
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from probe_end_unscale_m7 import pack, eval_mask, solve_with_null, sample_low_weight_on_pos
from probe_q2_rank2_joint import get_post_table, _mask_eval
from probe_q1_q2_low_surv import search_rank2_q2

def find_ultra_low_q1(X, y_pos, n_u=4500, seed=2026):
    rng = random.Random(seed)
    pos_ix = np.flatnonzero(y_pos == 1)
    neg_ix = np.flatnonzero(y_pos == 0)
    X_pos = X[pos_ix]; X_neg = X[neg_ix]
    D = X.shape[1]
    n_pos, n_neg = len(pos_ix), len(neg_ix)
    Xp_cols = [pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << n_neg) - 1

    pool = []
    seen = set()
    for t in range(n_u):
        tz = 28 if t % 3 == 0 else (27 if t % 3 == 1 else 26)
        res = sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=tz)
        if res is None: continue
        sc, um, vp, vn, wp, wn = res
        if wp > 20 or wp == 0 or um in seen: continue
        seen.add(um)
        pool.append((sc, um, vp, vn, wp, wn))
    pool.sort(key=lambda r: r[0], reverse=True)
    pool = pool[:450]
    print(f"Q1 pool: {len(pool)} forms (top wn-5wp: {[(r[4], r[5]) for r in pool[:8]]})", flush=True)

    # Test disjoint (U, V) pairs with wp_u + wp_v <= 29!
    best = []
    for i in range(len(pool)):
        _, mu, vpu, vnu, wpu, wnu = pool[i]
        for j in range(i + 1, len(pool)):
            _, mv, vpv, vnv, wpv, wnv = pool[j]
            if wpu + wpv > 29 or (vpu & vpv): continue
            # Rows on pos: S_U -> rhs=1, S_V -> rhs=0
            rows_u = [r for r in range(n_pos) if (vpu >> r) & 1]
            rows_v = [r for r in range(n_pos) if (vpv >> r) & 1]
            subX = X_pos[rows_u + rows_v]
            subY = np.array([1] * len(rows_u) + [0] * len(rows_v), dtype=np.uint8)
            la0, nulls = solve_with_null(subX, subY)
            if la0 is None: continue
            # Optimize La over up to 5 nullspace dims (32 combos)!
            def neg_of(m):
                v = 0
                while m:
                    lsb = m & -m; v ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
                return v
            vla0 = neg_of(la0)
            vns = [neg_of(nm) for nm in nulls[:5]]
            uv_n = vnu ^ vnv
            for cm in range(1 << len(vns)):
                vla = vla0; mla = la0
                for bi in range(len(vns)):
                    if (cm >> bi) & 1: vla ^= vns[bi]; mla ^= nulls[bi]
                q1_n = (all_n ^ vnu) ^ (vla & uv_n)
                sv = q1_n.bit_count()
                if sv <= 66:
                    best.append((sv + 63, sv, (mu ^ 1, mla, mu ^ mv)))
                q1_n2 = (all_n ^ vnv) ^ ((all_n ^ vla) & uv_n)
                sv2 = q1_n2.bit_count()
                if sv2 <= 66:
                    best.append((sv2 + 63, sv2, (mv ^ 1, mla ^ 1, mu ^ mv)))
    best.sort(key=lambda r: r[0])
    uniq = []; sm = set()
    for r in best:
        if r[2] not in sm: sm.add(r[2]); uniq.append(r)
    print(f"Found {len(uniq)} Q1s with <= 123 total survivors! Top 10:", flush=True)
    for r in uniq[:10]:
        print(f"  total={r[0]} (k7={r[1]}/192), masks={r[2]}")
    return uniq

def main():
    t0 = time.time()
    X, y_hi, _ = get_post_table()
    q1s = find_ultra_low_q1(X, y_hi, n_u=4500, seed=2026)
    for idx, (tot, k7, masks) in enumerate(q1s[:6]):
        res = search_rank2_q2(X, y_hi, masks, f"Q1#{idx}_{tot}", restarts=35, steps=450)
        if res is not None:
            Path(__file__).with_name("end_q2_rank2_sol.json").write_text(
                json.dumps({"q1": list(res[0]), "q2_rank2": list(res[1]), "surv": tot}, indent=2)
            )
            break
    print(f"Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
