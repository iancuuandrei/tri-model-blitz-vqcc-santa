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

def search_q1_low_survivors(X_aug, y_ge8, n, rng, n_trials=2000):
    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31
    best = (128, SC.POST_Q1)
    cands = []
    t0 = time.time()
    print("=== 1. SEARCHING LOW-SURVIVOR RANK-1 q1 (FIXED L0!=1!) ===")
    for tr in range(n_trials):
        # Pick 10..15 rows to set L0=0 and 15..19 rows to set L0=1 (total 29 rows -> exact non-constant L0!)
        k_zero = int(rng.integers(8, 15))
        k_one = 29 - k_zero
        pick = rng.choice(63, 29, replace=False)
        tgt = np.concatenate([np.zeros(k_zero, dtype=np.int64), np.ones(k_one, dtype=np.int64)])
        Xp = X_pos[pick]
        L0 = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(tgt))
        if L0 is None:
            continue
        v_p = eval_mask(X_pos, L0)
        Z_idx = np.flatnonzero(v_p == 0)
        if not (9 <= len(Z_idx) <= 18):
            continue
        O_idx = np.flatnonzero(v_p == 1)
        ns_Z = gf2_nullspace(X_pos[Z_idx])
        dZ = len(ns_Z)
        if dZ < 8:
            continue
        B_O = np.array([eval_mask(X_pos[O_idx], m) for m in ns_Z], dtype=np.int64)
        v_n_l0 = eval_mask(X_neg, L0)
        max_oa = 29 - len(Z_idx)
        for _ in range(120):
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
            if tot <= 118:
                cands.append((tot, (L0, m_A, best_mb)))
    print(f"Best q1: {best[0]} survivors ({len(cands)} <= 118) in {time.time()-t0:.1f}s")
    return best, cands

def hillclimb_rank2(X_aug, y, n, rng, n_restarts=150, steps_per_restart=80, label=""):
    """
    Find exact rank-2 quadratic y == L0 ^ (L1 & R1) ^ (L2 & R2) via alternating coordinate descent!
    On each step:
      Given L1 (and S of size ~58), solve (L0, R1) minimizing |D| by swapping rows in S with rows in D!
      Then swap L1 <-> R1 (keep the better direction!) to drive |D| from ~25 down to <= 14!
      Whenever |D| <= 19, run exact L2 nullspace search + linear R2 check!
    """
    m = len(y)
    t0 = time.time()
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    print(f"\n=== 2. HILL-CLIMBING RANK-2 QUAD [{label}] (m={m}, n={n}) ===")
    best_d = m
    best_l2 = m

    def solve_for_L1(L1, S):
        v1 = eval_mask(X_aug, L1)
        XS = X_aug[S]
        v1S = v1[S]
        cols_S = [pack(XS[:, j]) for j in range(n + 1)] + [pack(v1S & XS[:, j]) for j in range(1, n + 1)]
        sol = gf2_solve(cols_S, pack(y[S]))
        if sol is None:
            return None
        L0 = sol & ((1 << (n + 1)) - 1)
        R1 = (sol >> (n + 1)) << 1
        dis = eval_mask(X_aug, L0) ^ (v1 & eval_mask(X_aug, R1)) ^ y
        dc = int(dis.sum())
        if dc > m // 2:
            L0 ^= 1
            dis ^= 1
            dc = m - dc
        return dc, L0, R1, dis

    def check_L2_R2(L0, L1, R1, dis, dc):
        nonlocal best_l2
        D_idx = np.flatnonzero(dis == 1)
        Z_idx = np.flatnonzero(dis == 0)
        ns_D = gf2_nullspace(X_aug[D_idx])
        dD = len(ns_D)
        if dD == 0:
            return None
        B_Z = np.array([eval_mask(X_aug[Z_idx], mv) for mv in ns_D], dtype=np.int64)
        nz = len(Z_idx)
        nw = (nz + 63) // 64
        BZ_u64 = np.zeros((dD, nw), dtype=np.uint64)
        for i in range(dD):
            pv = pack(B_Z[i])
            for wi in range(nw):
                BZ_u64[i, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
        if dD <= 16:
            V = np.zeros((1, nw), dtype=np.uint64)
            for i in range(dD):
                V = np.vstack([V, V ^ BZ_u64[i]])
            wt = lut[V.view(np.uint8)].sum(axis=1)
            bk = int(wt.argmax())
            tot = dc + (nz - int(wt[bk]))
            if tot < best_l2:
                best_l2 = tot
                print(f"    [|D|={dc}, dim={dD}] NEW BEST L2_rows={tot} ({dc} D + {tot-dc} Z) ({time.time()-t0:.1f}s)")
            # Test all hyperplanes with tot <= n + 4 (<= 34)!
            cands_k = np.flatnonzero(wt >= nz - max(35 - dc, 2))
            for ck in cands_k[:64]:
                L2 = 1
                for bi in range(dD):
                    if (int(ck) >> bi) & 1:
                        L2 ^= ns_D[bi]
                sub_l2 = np.flatnonzero(eval_mask(X_aug, L2) == 1)
                Xl2 = X_aug[sub_l2]
                sol_r2 = gf2_solve([pack(Xl2[:, j]) for j in range(n + 1)], pack(dis[sub_l2]))
                if sol_r2 is not None:
                    pred = eval_mask(X_aug, L0) ^ (eval_mask(X_aug, L1) & eval_mask(X_aug, R1)) ^ (eval_mask(X_aug, L2) & eval_mask(X_aug, sol_r2))
                    assert np.array_equal(pred, y)
                    return (L0, L1, R1, L2, sol_r2, dc, len(sub_l2))
        else:
            # Sample 16384 random combinations in 2^dD (vectorized!)
            # Even better: pick 15 basis vectors and enum all 32768!
            V = np.zeros((1, nw), dtype=np.uint64)
            use = rng.choice(dD, 15, replace=False)
            for idx_u in use:
                V = np.vstack([V, V ^ BZ_u64[idx_u]])
            wt = lut[V.view(np.uint8)].sum(axis=1)
            bk = int(wt.argmax())
            tot = dc + (nz - int(wt[bk]))
            if tot < best_l2:
                best_l2 = tot
                print(f"    [|D|={dc}, dim={dD}->15] NEW BEST L2_rows={tot} ({time.time()-t0:.1f}s)")
            cands_k = np.flatnonzero(wt >= nz - max(35 - dc, 2))
            for ck in cands_k[:64]:
                L2 = 1
                for bi, idx_u in enumerate(use):
                    if (int(ck) >> bi) & 1:
                        L2 ^= ns_D[idx_u]
                sub_l2 = np.flatnonzero(eval_mask(X_aug, L2) == 1)
                Xl2 = X_aug[sub_l2]
                sol_r2 = gf2_solve([pack(Xl2[:, j]) for j in range(n + 1)], pack(dis[sub_l2]))
                if sol_r2 is not None:
                    pred = eval_mask(X_aug, L0) ^ (eval_mask(X_aug, L1) & eval_mask(X_aug, R1)) ^ (eval_mask(X_aug, L2) & eval_mask(X_aug, sol_r2))
                    assert np.array_equal(pred, y)
                    return (L0, L1, R1, L2, sol_r2, dc, len(sub_l2))
        return None

    for rs in range(n_restarts):
        L1 = int(rng.integers(1, 1 << (n + 1)))
        v1 = eval_mask(X_aug, L1)
        idx0 = np.flatnonzero(v1 == 0)
        idx1 = np.flatnonzero(v1 == 1)
        if len(idx0) < 25 or len(idx1) < 25:
            continue
        S = np.concatenate([rng.choice(idx0, min(29, len(idx0)), replace=False), rng.choice(idx1, min(29, len(idx1)), replace=False)])
        res = solve_for_L1(L1, S)
        if res is None:
            continue
        dc, L0, R1, dis = res
        for st in range(steps_per_restart):
            if dc < best_d:
                best_d = dc
                print(f"  [rs {rs}, st {st}] NEW MIN |D| = {dc}/{m} ({time.time()-t0:.1f}s)")
            if dc <= 19:
                hit = check_L2_R2(L0, L1, R1, dis, dc)
                if hit is not None:
                    print(f"  >>> BREAKTHROUGH!! EXACT RANK-2 QUAD FOUND!! {hit}")
                    return hit
            # Alternate between:
            # (a) swap L1 <-> R1 and pick 58 rows from current agreement set + 1-2 from D!
            # (b) keep L1 and replace 1-3 rows in S with rows from D!
            D_idx = np.flatnonzero(dis == 1)
            A_idx = np.flatnonzero(dis == 0)
            if st % 2 == 0 and R1 != 0:
                cand_L1 = R1
                vc = eval_mask(X_aug, cand_L1)
                a0 = A_idx[vc[A_idx] == 0]
                a1 = A_idx[vc[A_idx] == 1]
                d0 = D_idx[vc[D_idx] == 0]
                d1 = D_idx[vc[D_idx] == 1]
                if len(a0) + len(d0) >= 28 and len(a1) + len(d1) >= 28:
                    # Take ~26-28 from A and 1-3 from D on each side!
                    t_d0 = min(len(d0), int(rng.integers(0, 3)))
                    t_d1 = min(len(d1), int(rng.integers(0, 3)))
                    t_a0 = min(len(a0), 29 - t_d0)
                    t_a1 = min(len(a1), 29 - t_d1)
                    S2 = np.concatenate([
                        rng.choice(a0, t_a0, replace=False),
                        rng.choice(d0, t_d0, replace=False) if t_d0 else np.array([], dtype=np.int64),
                        rng.choice(a1, t_a1, replace=False),
                        rng.choice(d1, t_d1, replace=False) if t_d1 else np.array([], dtype=np.int64),
                    ])
                    res2 = solve_for_L1(cand_L1, S2)
                    if res2 is not None and res2[0] <= dc:
                        dc, L0, R1, dis = res2
                        L1 = cand_L1
                        S = S2
                        continue
            # Mutate S under same L1: swap 1-2 rows out of S with rows from D
            S2 = S.copy()
            k_sw = min(len(D_idx), int(rng.integers(1, 3)))
            if k_sw > 0:
                out_pos = rng.choice(len(S2), k_sw, replace=False)
                in_rows = rng.choice(D_idx, k_sw, replace=False)
                S2[out_pos] = in_rows
                res2 = solve_for_L1(L1, S2)
                if res2 is not None and res2[0] <= dc:
                    dc, L0, R1, dis = res2
                    S = S2
    print(f"Finished [{label}]: best |D|={best_d}/{m}, best L2_rows={best_l2} ({time.time()-t0:.1f}s)")
    return None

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
    rng = np.random.default_rng(1337)

    best_q1, cands = search_q1_low_survivors(X_aug, y_ge8, n, rng, n_trials=2500)
    tot, masks = best_q1
    q1_v = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
    assert np.all(q1_v[y_ge8 == 1] == 1)
    s_idx = np.flatnonzero(q1_v == 1)
    print(f"Testing hill-climb rank-2 q2 on best q1 ({len(s_idx)} survivors, masks={masks})...")
    hit = hillclimb_rank2(X_aug[s_idx], y_ge8[s_idx], n, rng, n_restarts=200, steps_per_restart=80, label=f"best_q1({len(s_idx)})")
    if hit is not None:
        print("FINAL WIN: q1=", masks, "q2=", hit)

if __name__ == "__main__":
    main()
