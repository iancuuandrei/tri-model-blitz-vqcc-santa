import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from rare import cols
from prefix import solve as gf2_solve
import scale as SC

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def eval_mask(X_aug, mask):
    out = np.zeros(X_aug.shape[0], dtype=np.int64)
    mm = mask
    j = 0
    while mm:
        if mm & 1:
            out ^= X_aug[:, j]
        mm >>= 1
        j += 1
    return out

def gf2_nullspace(M):
    m, n = M.shape
    rows = [0] * m
    for i in range(m):
        val = 0
        for j in range(n):
            if M[i, j]:
                val |= 1 << j
        rows[i] = val
    piv_col = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if (rows[i] >> c) & 1:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(m):
            if i != r and ((rows[i] >> c) & 1):
                rows[i] ^= rows[r]
        piv_col.append(c)
        r += 1
    piv_set = set(piv_col)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = 1 << fc
        for idx, pc in enumerate(piv_col):
            if (rows[idx] >> fc) & 1:
                vec |= 1 << pc
        basis.append(vec)
    return basis

def search_rank2_quad(X_aug, y, n, rng, n_trials=4000, label=""):
    """
    Find exact rank-2 quadratic: y == L0 ^ (L1 & R1) ^ (L2 & R2) on (X_aug, y) (m x (n+1)).
    Algorithm:
      Sample random L1, pick random subset S of 58 rows (out of m), solve exact rank-1 Q1 = L0 ^ (L1 & R1) on S!
      Let D = {i : Q1[i] != y[i]} be the disagreement set.
      If |D| <= 26, search ns(X_aug[D]) for hyperplane L2 == 1 on all D minimizing |{i not in D : L2[i] == 1}|.
      If total rows with L2 == 1 is <= n + 4, solve linear R2 == (y ^ Q1) on {L2 == 1}!!
      Wait: ALSO try flipping Q1 ^ 1 (D -> ~D) just in case!
      AND EVEN BETTER: once we find L1 with small |D|, locally mutate S (swap 1 row in S with 1 row in D) to shrink |D|!!
    """
    m = len(y)
    print(f"=== RANK-2 QUAD SEARCH [{label}]: m={m}, n={n} ===")
    best_d = m
    best_l2_tot = m
    t0 = time.time()
    all_idx = np.arange(m)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    for tr in range(n_trials):
        L1 = int(rng.integers(1, 1 << (n + 1)))
        v1 = eval_mask(X_aug, L1)
        # Pick 58 rows (prefer balanced v1=0 and v1=1: ~29 each!)
        idx0 = np.flatnonzero(v1 == 0)
        idx1 = np.flatnonzero(v1 == 1)
        k0 = min(29, len(idx0))
        k1 = min(29, len(idx1))
        if k0 + k1 < 50:
            continue
        S = np.concatenate([rng.choice(idx0, k0, replace=False), rng.choice(idx1, k1, replace=False)])
        XS = X_aug[S]
        v1S = v1[S]
        cols_S = [pack(XS[:, j]) for j in range(n + 1)] + [pack(v1S & XS[:, j]) for j in range(1, n + 1)]
        sol = gf2_solve(cols_S, pack(y[S]))
        if sol is None:
            continue
        L0 = sol & ((1 << (n + 1)) - 1)
        R1 = (sol >> (n + 1)) << 1
        q1_all = eval_mask(X_aug, L0) ^ (v1 & eval_mask(X_aug, R1))
        dis = q1_all ^ y
        dc = int(dis.sum())
        if dc > m // 2:
            L0 ^= 1
            dis ^= 1
            dc = m - dc
        if dc < best_d:
            best_d = dc
            print(f"  [tr {tr}] new min |D| = {dc}/{m} ({time.time()-t0:.1f}s)")
        # If dc <= 24, check L2 & R2!
        if dc <= 24:
            D_idx = np.flatnonzero(dis == 1)
            Z_idx = np.flatnonzero(dis == 0)
            ns_D = gf2_nullspace(X_aug[D_idx])
            dD = len(ns_D)
            if dD == 0:
                continue
            # Evaluate ns_D on Z_idx and search for L2 == 1 on D_idx minimizing 1s on Z_idx!
            # Wait: L2 = 1 ^ lin_comb(ns_D), so on Z_idx, L2 == 0 iff lin_comb(B_Z) == 1!
            # We want MAX weight of lin_comb(B_Z)!
            B_Z = np.array([eval_mask(X_aug[Z_idx], mv) for mv in ns_D], dtype=np.int64)
            nz = len(Z_idx)
            nw = (nz + 63) // 64
            BZ_u64 = np.zeros((dD, nw), dtype=np.uint64)
            for i in range(dD):
                pv = pack(B_Z[i])
                for wi in range(nw):
                    BZ_u64[i, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
            if dD <= 15:
                # Exact enumeration of ALL 2^dD (<= 32768) hyperplanes!
                V = np.zeros((1, nw), dtype=np.uint64)
                for i in range(dD):
                    V = np.vstack([V, V ^ BZ_u64[i]])
                wt = lut[V.view(np.uint8)].sum(axis=1)
                best_k = int(wt.argmax())
                rem_z = nz - int(wt[best_k])
                tot_l2 = dc + rem_z
                if tot_l2 < best_l2_tot:
                    best_l2_tot = tot_l2
                    print(f"    [tr {tr}] |D|={dc} (dim={dD}) -> best L2 leaves {tot_l2} rows ({dc} D + {rem_z} Z)")
                # Check top candidates for exact linear R2!
                top_ks = np.flatnonzero(wt >= nz - max(32 - dc, 5))
                if len(top_ks) == 0:
                    top_ks = [best_k]
                for ck in top_ks[:20]:
                    L2 = 1
                    for bi in range(dD):
                        if (int(ck) >> bi) & 1:
                            L2 ^= ns_D[bi]
                    sub_l2 = np.flatnonzero(eval_mask(X_aug, L2) == 1)
                    if len(sub_l2) > n + 6:
                        continue
                    Xl2 = X_aug[sub_l2]
                    sol_r2 = gf2_solve([pack(Xl2[:, j]) for j in range(n + 1)], pack(dis[sub_l2]))
                    if sol_r2 is not None:
                        pred = eval_mask(X_aug, L0) ^ (v1 & eval_mask(X_aug, R1)) ^ (eval_mask(X_aug, L2) & eval_mask(X_aug, sol_r2))
                        assert np.array_equal(pred, y)
                        print(f"  >>> EUREKA!! EXACT RANK-2 QUAD FOUND ON {label} (m={m})!! L0={L0}, L1={L1}, R1={R1}, L2={L2}, R2={sol_r2} (|D|={dc}, L2_rows={len(sub_l2)})!!")
                        return (L0, L1, R1, L2, sol_r2)
            else:
                # Sample 8192 random combinations
                for _ in range(400):
                    cb = int(rng.integers(1, 1 << dD))
                    L2 = 1
                    for bi in range(dD):
                        if (cb >> bi) & 1:
                            L2 ^= ns_D[bi]
                    sub_l2 = np.flatnonzero(eval_mask(X_aug, L2) == 1)
                    if len(sub_l2) <= n + 4:
                        Xl2 = X_aug[sub_l2]
                        sol_r2 = gf2_solve([pack(Xl2[:, j]) for j in range(n + 1)], pack(dis[sub_l2]))
                        if sol_r2 is not None:
                            pred = eval_mask(X_aug, L0) ^ (v1 & eval_mask(X_aug, R1)) ^ (eval_mask(X_aug, L2) & eval_mask(X_aug, sol_r2))
                            assert np.array_equal(pred, y)
                            print(f"  >>> EUREKA!! EXACT RANK-2 QUAD FOUND ON {label} (m={m})!! (|D|={dc}, L2_rows={len(sub_l2)})!!")
                            return (L0, L1, R1, L2, sol_r2)
    print(f"  [{label}] finished {n_trials} trials in {time.time()-t0:.1f}s: best |D|={best_d}, best L2_rows={best_l2_tot}")
    return None

def search_q1_min_survivors(X_aug, y_ge8, n, rng, n_trials=2000):
    """
    Find rank-1 q1 = L0 ^ (A & B) == 1 on ALL 63 k>=8 rows with MINIMUM survivors on k==7 (192 rows)!
    Key trick from POST_Q1 anatomy:
      Pick L0 with SMALL |Z| = |{k>=8 : L0 == 0}| (around 13..18), AND ALSO pick A, B to MINIMIZE survivors on k==7!
    """
    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31
    best = (128, SC.POST_Q1)
    # To get small |Z| on X_pos (63 rows): pick 28 random rows of X_pos and solve L0 == 1 on them!
    # Wait: if L0 == 1 on 28 rows of X_pos, on the other 35 rows L0 == 1 on ~17.5 -> |Z| ~ 17.5 (std 3.0 -> easily gets |Z| = 10..15!!)
    print(f"\n=== SEARCHING FOR LOW-SURVIVOR RANK-1 q1 (baseline 128) ===")
    t0 = time.time()
    for tr in range(n_trials):
        pick = rng.choice(63, 29, replace=False)
        Xp = X_pos[pick]
        L0 = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(np.ones(29, dtype=np.int64)))
        if L0 is None:
            continue
        v_p = eval_mask(X_pos, L0)
        Z_idx = np.flatnonzero(v_p == 0)
        if not (8 <= len(Z_idx) <= 17):
            continue
        O_idx = np.flatnonzero(v_p == 1)
        ns_Z = gf2_nullspace(X_pos[Z_idx])
        dZ = len(ns_Z)
        if dZ < 10:
            continue
        B_O = np.array([eval_mask(X_pos[O_idx], m) for m in ns_Z], dtype=np.int64)
        v_n_l0 = eval_mask(X_neg, L0)
        max_oa = 28 - len(Z_idx)
        for _ in range(150):
            cb = int(rng.integers(1, 1 << dZ))
            oa_vec = np.ones(len(O_idx), dtype=np.int64)
            m_A = 1
            for bi in range(dZ):
                if (cb >> bi) & 1:
                    oa_vec ^= B_O[bi]
                    m_A ^= ns_Z[bi]
            oa_cnt = int(oa_vec.sum())
            if oa_cnt > max_oa:
                continue
            M_B = np.vstack([X_pos[Z_idx], X_pos[O_idx[oa_vec == 1]]])
            t_B = np.concatenate([np.ones(len(Z_idx), dtype=np.int64), np.zeros(oa_cnt, dtype=np.int64)])
            sol_B = gf2_solve([pack(M_B[:, j]) for j in range(n + 1)], pack(t_B))
            if sol_B is None:
                continue
            ns_B = gf2_nullspace(M_B)
            a_neg = eval_mask(X_neg, m_A)
            b_neg_base = eval_mask(X_neg, sol_B)
            cur = v_n_l0 ^ (a_neg & b_neg_base)
            best_neg = int(cur.sum())
            best_mb = sol_B
            if 1 <= len(ns_B) <= 9:
                u_negs = [eval_mask(X_neg, mb) & a_neg for mb in ns_B]
                cur_m = sol_B
                for step in range(1, 1 << len(ns_B)):
                    bit = (step & -step).bit_length() - 1
                    cur ^= u_negs[bit]
                    cur_m ^= ns_B[bit]
                    sc = int(cur.sum())
                    if sc < best_neg:
                        best_neg = sc
                        best_mb = cur_m
            tot = 63 + best_neg
            if tot < best[0]:
                best = (tot, (L0, m_A, best_mb))
                print(f"  [tr {tr}] NEW BEST q1: {tot} survivors ({best_neg} neg, |Z|={len(Z_idx)}, |O_A|={oa_cnt}, dim_B={len(ns_B)}) ({time.time()-t0:.1f}s)")
    print(f"Best q1 found: {best[0]} survivors, masks={best[1]} ({time.time()-t0:.1f}s)")
    return best

def main():
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)
    X_aug = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    y_ge8 = (k_route >= 8).astype(np.int64)
    rng = np.random.default_rng(314159)

    # First shrink q1 survivors as low as possible!
    best_tot, best_q1 = search_q1_min_survivors(X_aug, y_ge8, n, rng, n_trials=600)
    q1_v = eval_mask(X_aug, best_q1[0]) ^ (eval_mask(X_aug, best_q1[1]) & eval_mask(X_aug, best_q1[2]))
    assert np.all(q1_v[y_ge8 == 1] == 1)
    s_idx = np.flatnonzero(q1_v == 1)
    print(f"\nNow running Rank-2 q2 search on best q1 ({len(s_idx)} survivors)...")
    res = search_rank2_quad(X_aug[s_idx], y_ge8[s_idx], n, rng, n_trials=4000, label=f"best_q1({len(s_idx)})")
    if res is not None:
        print("SUCCESS: DROP-IN -1.0 T CLASSIFIER FOUND! q1=", best_q1, "q2=", res)

if __name__ == "__main__":
    main()
