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

def search_q1_smart(X_aug, y_ge8, n, rng, n_l0=800):
    """
    Construct low-survivor rank-1 q1 = L0 ^ (A & B) == 1 on ALL 63 k>=8 rows!
    Key fix:
      1) Pick L0 with |Z| in 10..17 on X_pos AND LOW weight on X_neg (<= 88/192!).
      2) For A: SOLVE A == 1 on Z (|Z| rows) AND A == 0 on (29 - |Z|) rows of O (exact linear solve -> oa_cnt ~ 10..15 EVERY TIME!!).
      3) For B: SOLVE B == 1 on Z AND B == 0 on O_A, then exhaustively optimize B over ns(M_B) to MINIMIZE X_neg survivors!!
      4) ALSO optimize A & B with a 1-step swap (A <-> B)!!
    """
    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31
    best = (128, SC.POST_Q1)
    hits_good = []
    t0 = time.time()
    n_valid_ab = 0
    print("=== 1. SMART LOW-SURVIVOR RANK-1 q1 SEARCH (baseline=128) ===")

    for tr in range(n_l0):
        # Sample L0 with |Z| in 10..18 AND low neg weight!
        kz = int(rng.integers(1, 5))
        pick = rng.choice(63, 29, replace=False)
        tgt = np.concatenate([np.zeros(kz, dtype=np.int64), np.ones(29 - kz, dtype=np.int64)])
        Xp = X_pos[pick]
        L0 = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(tgt))
        if L0 is None:
            continue
        v_p = eval_mask(X_pos, L0)
        Z_idx = np.flatnonzero(v_p == 0)
        nz_p = len(Z_idx)
        if not (9 <= nz_p <= 18):
            continue
        v_n_l0 = eval_mask(X_neg, L0)
        # Prefer L0 with low/moderate weight on X_neg? Wait: if L0=1 on X_neg, A&B=1 kills it!
        # Wait: when L0=0 on X_neg (count n0), A&B=1 ADDS a survivor; when L0=1 on X_neg (count n1), A&B=1 KILLS a survivor!
        # Since A&B has density ~1/4 (or higher if A and B overlap on L0==1!), we want SMALL n1 AND B chosen to overlap A on L0==1!
        O_idx = np.flatnonzero(v_p == 1)
        max_oa = 28 - nz_p
        k_o_zero = min(len(O_idx), 29 - nz_p)
        if k_o_zero < 8:
            continue
        for _ in range(15):
            o_pick = rng.choice(O_idx, k_o_zero, replace=False)
            M_A = np.vstack([X_pos[Z_idx], X_pos[o_pick]])
            t_A = np.concatenate([np.ones(nz_p, dtype=np.int64), np.zeros(k_o_zero, dtype=np.int64)])
            m_A = gf2_solve([pack(M_A[:, j]) for j in range(n + 1)], pack(t_A))
            if m_A is None:
                continue
            oa_vec = eval_mask(X_pos[O_idx], m_A)
            oa_cnt = int(oa_vec.sum())
            if oa_cnt > max_oa:
                continue
            # Solve B == 1 on Z, B == 0 on O_A!
            M_B = np.vstack([X_pos[Z_idx], X_pos[O_idx[oa_vec == 1]]])
            t_B = np.concatenate([np.ones(nz_p, dtype=np.int64), np.zeros(oa_cnt, dtype=np.int64)])
            sol_B = gf2_solve([pack(M_B[:, j]) for j in range(n + 1)], pack(t_B))
            if sol_B is None:
                continue
            n_valid_ab += 1
            ns_B = gf2_nullspace(M_B)
            a_neg = eval_mask(X_neg, m_A)
            b_neg_base = eval_mask(X_neg, sol_B)
            cur = v_n_l0 ^ (a_neg & b_neg_base)
            best_neg = int(cur.sum())
            best_mb = sol_B
            dB = min(len(ns_B), 10)
            if dB >= 1:
                u_negs = [eval_mask(X_neg, mb) & a_neg for mb in ns_B[:dB]]
                cur_m = sol_B
                for step in range(1, 1 << dB):
                    bit = (step & -step).bit_length() - 1
                    cur ^= u_negs[bit]
                    cur_m ^= ns_B[bit]
                    sc = int(cur.sum())
                    if sc < best_neg:
                        best_neg = sc
                        best_mb = cur_m
            # NOW 1-STEP ALTERNATION: fix best_mb, optimize m_A over ns(M_A_eff)!!
            ob_vec = eval_mask(X_pos[O_idx], best_mb)
            ob_cnt = int(ob_vec.sum())
            if nz_p + ob_cnt <= 29:
                M_A2 = np.vstack([X_pos[Z_idx], X_pos[O_idx[ob_vec == 1]]])
                ns_A2 = gf2_nullspace(M_A2)
                b_neg = eval_mask(X_neg, best_mb)
                cur = v_n_l0 ^ (a_neg & b_neg)
                dA = min(len(ns_A2), 10)
                if dA >= 1:
                    u_negs = [eval_mask(X_neg, ma) & b_neg for ma in ns_A2[:dA]]
                    cur_m = m_A
                    for step in range(1, 1 << dA):
                        bit = (step & -step).bit_length() - 1
                        cur ^= u_negs[bit]
                        cur_m ^= ns_A2[bit]
                        sc = int(cur.sum())
                        if sc < best_neg:
                            best_neg = sc
                            m_A = cur_m
            tot = 63 + best_neg
            if tot < best[0]:
                best = (tot, (L0, m_A, best_mb))
                print(f"  [tr {tr}, valid_ab={n_valid_ab}] NEW BEST q1: {tot} survivors ({best_neg} neg, |Z|={nz_p}, |O_A|={oa_cnt}, |O_B|={ob_cnt}) ({time.time()-t0:.1f}s)")
            if tot <= 120:
                hits_good.append((tot, (L0, m_A, best_mb)))
    hits_good.sort(key=lambda z: z[0])
    print(f"Done smart q1 search: valid_ab={n_valid_ab}, best={best[0]} survivors, <=120 count={len(hits_good)} ({time.time()-t0:.1f}s)")
    return best, hits_good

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
    rng = np.random.default_rng(77777)

    best_q1, hits = search_q1_smart(X_aug, y_ge8, n, rng, n_l0=1500)
    tot, masks = best_q1
    q1_v = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
    assert np.all(q1_v[y_ge8 == 1] == 1)
    assert int(q1_v.sum()) == tot
    s_idx = np.flatnonzero(q1_v == 1)
    print(f"\nBest q1 verified: {len(s_idx)} survivors, masks={masks}")

    # Run aggressive rank-2 solver on this best q1!
    from s1f_rank2_strike import solve_rank2_aggressive
    hit = solve_rank2_aggressive(X_aug[s_idx], y_ge8[s_idx], n, rng, time_budget=35.0, label=f"smart_q1({len(s_idx)})")
    if hit is not None:
        print("\n>>> DROP-IN -1.0 T CLASSIFIER FOUND!! q1=", masks, "q2=", hit)

if __name__ == "__main__":
    main()
