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

def search_q1_min(X_aug, y_ge8, n, rng, n_l0=1500):
    """Find rank-1 q1 = L0 ^ (A & B) == 1 on ALL 63 k>=8 rows with MINIMUM survivors on k==7 (192 rows)!"""
    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31
    best = (128, SC.POST_Q1)
    top_q1s = [(128, SC.POST_Q1)]
    t0 = time.time()
    print("=== 1. SEARCHING LOW-SURVIVOR RANK-1 q1 (baseline=128) ===")
    valid_l0 = 0
    for tr in range(n_l0):
        # Solve L0=0 on 1..3 rows and L0=1 on 28..26 rows (total 29) -> non-constant L0 with |Z| ~ 14..20!
        kz = int(rng.integers(1, 5))
        ko = 29 - kz
        pick = rng.choice(63, 29, replace=False)
        tgt = np.concatenate([np.zeros(kz, dtype=np.int64), np.ones(ko, dtype=np.int64)])
        Xp = X_pos[pick]
        L0 = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(tgt))
        if L0 is None:
            continue
        v_p = eval_mask(X_pos, L0)
        Z_idx = np.flatnonzero(v_p == 0)
        if not (9 <= len(Z_idx) <= 19):
            continue
        valid_l0 += 1
        O_idx = np.flatnonzero(v_p == 1)
        ns_Z = gf2_nullspace(X_pos[Z_idx])
        dZ = len(ns_Z)
        if dZ < 8:
            continue
        B_O = np.array([eval_mask(X_pos[O_idx], m) for m in ns_Z], dtype=np.int64)
        v_n_l0 = eval_mask(X_neg, L0)
        max_oa = 28 - len(Z_idx)
        # Also evaluate ns_Z on X_neg? No, sample A minimizing |O_A| first!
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
                print(f"  [tr {tr}, valid_l0={valid_l0}] NEW BEST q1: {tot} survivors ({best_neg} neg, |Z|={len(Z_idx)}, |O_A|={oa_cnt}, dim_B={len(ns_B)}) ({time.time()-t0:.1f}s)")
            if tot <= 122:
                top_q1s.append((tot, (L0, m_A, best_mb)))
    top_q1s.sort(key=lambda z: z[0])
    print(f"Done q1 search: valid_l0={valid_l0}, best={best[0]} survivors, <=122 count={len(top_q1s)} ({time.time()-t0:.1f}s)")
    return best, top_q1s

def solve_rank2_aggressive(X_aug, y, n, rng, time_budget=25.0, label=""):
    """
    Aggressive alternating rank-2 solver: y == L0 ^ (L1 & R1) ^ (L2 & R2).
    Uses:
      1) Fast random restarts + greedy coordinate descent on (L1, R1) to push |D| <= 16.
      2) For EVERY |D| <= 18, BOTH:
         (a) exact L2 in ns(D) -> linear R2 on {L2==1}, AND
         (b) exact joint solve [L0, L1*X, L2*X] == y for the top 32 low-weight L2s in ns(D)!!
    """
    m = len(y)
    t0 = time.time()
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    print(f"\n=== 2. AGGRESSIVE RANK-2 SOLVER [{label}] (m={m}, n={n}, budget={time_budget}s) ===")
    best_d = m
    best_l2 = m
    base_cols_all = [pack(X_aug[:, j]) for j in range(n + 1)]
    y_all_pk = pack(y)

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
        use = np.arange(dD) if dD <= 16 else rng.choice(dD, 16, replace=False)
        V = np.zeros((1, nw), dtype=np.uint64)
        for idx_u in use:
            V = np.vstack([V, V ^ BZ_u64[idx_u]])
        wt = lut[V.view(np.uint8)].sum(axis=1)
        bk = int(wt.argmax())
        tot = dc + (nz - int(wt[bk]))
        if tot < best_l2:
            best_l2 = tot
            print(f"    [|D|={dc}, dim={dD}] NEW BEST L2_rows={tot} ({dc} D + {tot-dc} Z) ({time.time()-t0:.1f}s)")
        # Check top 16 L2 hyperplanes (both direct R2 AND joint (L0, R1, R2)!)
        top_ks = np.argsort(wt)[-16:]
        v1 = eval_mask(X_aug, L1)
        cols_L1 = [pack(v1 & X_aug[:, j]) for j in range(1, n + 1)]
        for ck in reversed(top_ks):
            L2 = 1
            for bi, idx_u in enumerate(use):
                if (int(ck) >> bi) & 1:
                    L2 ^= ns_D[idx_u]
            v2 = eval_mask(X_aug, L2)
            sub_l2 = np.flatnonzero(v2 == 1)
            # Direct R2 check
            if len(sub_l2) <= n + 8:
                Xl2 = X_aug[sub_l2]
                sol_r2 = gf2_solve([pack(Xl2[:, j]) for j in range(n + 1)], pack(dis[sub_l2]))
                if sol_r2 is not None:
                    pred = eval_mask(X_aug, L0) ^ (v1 & eval_mask(X_aug, R1)) ^ (v2 & eval_mask(X_aug, sol_r2))
                    assert np.array_equal(pred, y)
                    return ("direct", L0, L1, R1, L2, sol_r2, dc, len(sub_l2))
            # Joint (L0, R1, R2) check on all m rows!
            sol_j = gf2_solve(base_cols_all + cols_L1 + [pack(v2 & X_aug[:, j]) for j in range(1, n + 1)], y_all_pk)
            if sol_j is not None:
                jL0 = sol_j & ((1 << (n + 1)) - 1)
                jR1 = ((sol_j >> (n + 1)) & ((1 << n) - 1)) << 1
                jR2 = (sol_j >> (2 * n + 1)) << 1
                pred = eval_mask(X_aug, jL0) ^ (v1 & eval_mask(X_aug, jR1)) ^ (v2 & eval_mask(X_aug, jR2))
                assert np.array_equal(pred, y)
                return ("joint", jL0, L1, jR1, L2, jR2, dc, len(sub_l2))
        return None

    rs = 0
    while time.time() - t0 < time_budget:
        rs += 1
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
        stall = 0
        for st in range(120):
            if time.time() - t0 >= time_budget:
                break
            if dc < best_d:
                best_d = dc
                print(f"  [rs {rs}, st {st}] NEW MIN |D| = {dc}/{m} ({time.time()-t0:.1f}s)")
            if dc <= 17:
                hit = check_L2_R2(L0, L1, R1, dis, dc)
                if hit is not None:
                    print(f"  >>> EUREKA!! EXACT RANK-2 QUAD FOUND!! {hit}")
                    return hit
            D_idx = np.flatnonzero(dis == 1)
            A_idx = np.flatnonzero(dis == 0)
            improved = False
            # Try 6 candidate moves (mix of L1<->R1 swap + S mutations) and take best!
            best_cand = None
            for mv in range(6):
                if mv < 3 and R1 != 0:
                    cand_L1 = R1
                    vc = eval_mask(X_aug, cand_L1)
                    a0 = A_idx[vc[A_idx] == 0]; a1 = A_idx[vc[A_idx] == 1]
                    d0 = D_idx[vc[D_idx] == 0]; d1 = D_idx[vc[D_idx] == 1]
                    if len(a0) + len(d0) < 28 or len(a1) + len(d1) < 28:
                        continue
                    td0 = min(len(d0), int(rng.integers(1, 4)))
                    td1 = min(len(d1), int(rng.integers(1, 4)))
                    ta0 = min(len(a0), 29 - td0); ta1 = min(len(a1), 29 - td1)
                    S2 = np.concatenate([
                        rng.choice(a0, ta0, replace=False),
                        rng.choice(d0, td0, replace=False) if td0 else np.array([], dtype=np.int64),
                        rng.choice(a1, ta1, replace=False),
                        rng.choice(d1, td1, replace=False) if td1 else np.array([], dtype=np.int64),
                    ])
                else:
                    cand_L1 = L1
                    S2 = S.copy()
                    ksw = min(len(D_idx), int(rng.integers(1, 4)))
                    if ksw == 0: continue
                    S2[rng.choice(len(S2), ksw, replace=False)] = rng.choice(D_idx, ksw, replace=False)
                r2 = solve_for_L1(cand_L1, S2)
                if r2 is not None and (best_cand is None or r2[0] < best_cand[0]):
                    best_cand = (r2[0], cand_L1, S2, r2)
            if best_cand is not None and best_cand[0] <= dc:
                if best_cand[0] < dc:
                    stall = 0
                else:
                    stall += 1
                _, L1, S, (dc, L0, R1, dis) = best_cand
            else:
                stall += 1
            if stall >= 15:
                break
    print(f"Finished [{label}]: {rs} restarts, best |D|={best_d}/{m}, best L2_rows={best_l2} ({time.time()-t0:.1f}s)")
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
    rng = np.random.default_rng(20261227)

    best_q1, top_q1s = search_q1_min(X_aug, y_ge8, n, rng, n_l0=2000)
    tot, masks = best_q1
    q1_v = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
    assert np.all(q1_v[y_ge8 == 1] == 1)
    s_idx = np.flatnonzero(q1_v == 1)
    hit = solve_rank2_aggressive(X_aug[s_idx], y_ge8[s_idx], n, rng, time_budget=30.0, label=f"best_q1({len(s_idx)})")
    if hit is not None:
        print("\n>>> DROP-IN -1.0 T CLASSIFIER READY!! q1 =", masks, "q2 =", hit)

if __name__ == "__main__":
    main()
