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

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)  # 30
    X = np.column_stack(post).astype(np.int64)
    X_aug = np.column_stack([np.ones(255, dtype=np.int64), X])
    y_ge8 = (k_route >= 8).astype(np.int64)
    pos_idx = np.flatnonzero(y_ge8 == 1)  # 63
    neg_idx = np.flatnonzero(y_ge8 == 0)  # 192
    X_pos = X_aug[pos_idx]
    X_neg = X_aug[neg_idx]
    rng = np.random.default_rng(98765)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # === PART 1: FIXED NON-TRIVIAL `one_product` FOR RANK-1 q1 (DROP col 0 FROM L0 SO L0!=1!!) ===
    print("=== PART 1: NON-TRIVIAL RANK-1 q1 SEARCH (L0 has const=0!) ===")
    # Notice: POST_Q1 ALSO had L0_b & 1 == 0! Dropping col 0 eliminates trivial L0=1, B=0!
    base63_no1 = [pack(X_pos[:, j]) for j in range(1, n + 1)]
    ones63 = pack(np.ones(63, dtype=np.int64))
    best_q1 = (128, SC.POST_Q1)
    hits1 = 0
    for tr in range(12000):
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X_pos, A)
        sol = gf2_solve(base63_no1 + [pack(a63 & X_pos[:, j]) for j in range(1, n + 1)], ones63)
        if sol is None:
            continue
        hits1 += 1
        L0 = (sol & ((1 << n) - 1)) << 1
        B = (sol >> n) << 1
        q1_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A) & eval_mask(X_neg, B))
        tot = 63 + int(q1_n.sum())
        if tot < best_q1[0]:
            best_q1 = (tot, (L0, A, B))
            print(f"  [tr {tr}, hits={hits1}] NEW BEST rank-1 q1: {tot} survivors ({tot-63} neg) masks={(L0, A, B)} ({time.time()-t0:.1f}s)")
    print(f"Part 1 done in {time.time()-t0:.1f}s: hits={hits1}, best_q1={best_q1[0]} survivors")

    # === PART 2: RANK-2 q1 (2.0 T) + RANK-1 q2 (1.0 T) + settle_seven (1.0 T) -> NET -0.5 T GUARANTEED!! ===
    # Search for rank-2 q1 = L0 ^ (A1 & B1) ^ (A2 & B2) == 1 on ALL 63 pos rows,
    # minimizing surviving neg rows (target: <= 16 neg rows -> instant exact rank-1 q2 = 1 ^ (H1 & H2)!!)!
    print("\n=== PART 2: RANK-2 q1 ALTERNATING MINIMIZER (TARGET <= 18 NEG SURVIVORS -> RANK-1 q2 = -0.5 T!) ===")
    t2 = time.time()
    best_r2_neg = 192
    best_r2_q1 = None

    def solve_r2_q1(A1, A2, neg_zero_idx):
        # Solve L0 ^ (A1 & B1) ^ (A2 & B2) == 1 on all 63 pos_idx AND == 0 on neg_zero_idx!
        sub_idx = np.concatenate([pos_idx, neg_idx[neg_zero_idx]])
        Xsub = X_aug[sub_idx]
        ysub = np.concatenate([np.ones(63, dtype=np.int64), np.zeros(len(neg_zero_idx), dtype=np.int64)])
        v1 = eval_mask(Xsub, A1)
        v2 = eval_mask(Xsub, A2)
        cols = (
            [pack(Xsub[:, j]) for j in range(n + 1)]
            + [pack(v1 & Xsub[:, j]) for j in range(1, n + 1)]
            + [pack(v2 & Xsub[:, j]) for j in range(1, n + 1)]
        )
        sol = gf2_solve(cols, pack(ysub))
        if sol is None:
            return None
        L0 = sol & ((1 << (n + 1)) - 1)
        B1 = ((sol >> (n + 1)) & ((1 << n) - 1)) << 1
        B2 = (sol >> (2 * n + 1)) << 1
        # Evaluate on ALL X_neg!
        q1_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A1) & eval_mask(X_neg, B1)) ^ (eval_mask(X_neg, A2) & eval_mask(X_neg, B2))
        return int(q1_n.sum()), L0, B1, B2, q1_n

    def try_rank1_q2(surv_neg_local):
        # surv_neg_local are indices in 0..191 of surviving neg rows!
        # Want H1 & H2 == 1 on ALL surv_neg_local, and == 0 on ALL 63 X_pos!
        # Then q2 = 1 ^ (H1 & H2) is == 1 on ALL 63 X_pos and == 0 on ALL surv_neg_local!
        ns_N = gf2_nullspace(X_neg[surv_neg_local])
        dN = len(ns_N)
        if dN == 0:
            return None
        # Evaluate ns_N on X_pos (63 rows -> fits in ONE uint64!!)
        B_P = np.array([pack(eval_mask(X_pos, mv)) for mv in ns_N], dtype=np.uint64)
        # H1 = 1 ^ lin_comb(ns_N) -> on X_pos, H1 == 0 iff lin_comb(B_P) == 1!
        # We want max weight of lin_comb(B_P)!
        use = np.arange(dN) if dN <= 16 else rng.choice(dN, 16, replace=False)
        V = np.zeros(1, dtype=np.uint64)
        for u_i in use:
            V = np.concatenate([V, V ^ B_P[u_i]])
        wt = lut[V.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        # Check top 32 H1 hyperplanes!
        top_ks = np.argsort(wt)[-32:]
        best_rem_p = 63 - int(wt[top_ks[-1]])
        for ck in reversed(top_ks):
            H1 = 1
            for bi, u_i in enumerate(use):
                if (int(ck) >> bi) & 1:
                    H1 ^= ns_N[u_i]
            rem_p = np.flatnonzero(eval_mask(X_pos, H1) == 1)
            # Solve H2 == 1 on surv_neg_local AND H2 == 0 on rem_p!
            M2 = np.vstack([X_neg[surv_neg_local], X_pos[rem_p]])
            t2_v = np.concatenate([np.ones(len(surv_neg_local), dtype=np.int64), np.zeros(len(rem_p), dtype=np.int64)])
            H2 = gf2_solve([pack(M2[:, j]) for j in range(n + 1)], pack(t2_v))
            if H2 is not None:
                return ("H1&H2", H1, H2, len(rem_p))
        # Also test general rank-1 q2 = L0 ^ (A & B) on (X_pos + X_neg[surv_neg_local])!
        X_s = np.vstack([X_pos, X_neg[surv_neg_local]])
        y_s = np.concatenate([np.ones(63, dtype=np.int64), np.zeros(len(surv_neg_local), dtype=np.int64)])
        base_s = [pack(X_s[:, j]) for j in range(n + 1)]
        ys_pk = pack(y_s)
        for _ in range(100):
            A = int(rng.integers(1, 1 << (n + 1)))
            va = eval_mask(X_s, A)
            sol = gf2_solve(base_s + [pack(va & X_s[:, j]) for j in range(1, n + 1)], ys_pk)
            if sol is not None:
                L0_2 = sol & ((1 << (n + 1)) - 1)
                B_2 = (sol >> (n + 1)) << 1
                return ("gen_r1", L0_2, A, B_2, best_rem_p)
        return ("fail", best_rem_p)

    # Run alternating hill-climbing for 25 seconds!
    rs = 0
    found_r2_r1 = None
    while time.time() - t2 < 25.0 and found_r2_r1 is None:
        rs += 1
        A1 = int(rng.integers(1, 1 << (n + 1)))
        A2 = int(rng.integers(1, 1 << (n + 1)))
        nz_pick = rng.choice(192, 23, replace=False)
        res = solve_r2_q1(A1, A2, nz_pick)
        if res is None:
            continue
        sc, L0, B1, B2, q1_n = res
        stall = 0
        for st in range(100):
            if time.time() - t2 >= 25.0:
                break
            if sc < best_r2_neg:
                best_r2_neg = sc
                best_r2_q1 = (L0, A1, B1, A2, B2)
                print(f"  [rs {rs}, st {st}] NEW MIN rank-2 q1 neg survivors = {sc}/192 (tot={63+sc}) ({time.time()-t2:.1f}s)")
            if sc <= 26:
                surv_local = np.flatnonzero(q1_n == 1)
                chk = try_rank1_q2(surv_local)
                if chk is not None and chk[0] != "fail":
                    found_r2_r1 = (sc, (L0, A1, B1, A2, B2), chk)
                    print(f"  >>> BREAKTHROUGH!! RANK-2 q1 ({sc} neg, tot={63+sc}) + RANK-1 q2 FOUND!! (-0.5 T!!) {chk}")
                    break
                elif chk is not None and sc == best_r2_neg:
                    print(f"    (at neg={sc}, best H1 rem_pos={chk[1]}/63)")
            # Alternating move: pick 23 neg rows (mostly from killed set q1_n==0 + 2-4 from surviving set q1_n==1!)
            # and swap (A1, A2) <-> (B1, B2) (or 1 of them!)
            k_idx = np.flatnonzero(q1_n == 0)
            s_idx = np.flatnonzero(q1_n == 1)
            best_mv = None
            for mv in range(6):
                if mv < 3 and B1 != 0 and B2 != 0:
                    cA1, cA2 = B1, B2
                elif mv == 3 and B1 != 0:
                    cA1, cA2 = B1, A2
                elif mv == 4 and B2 != 0:
                    cA1, cA2 = A1, B2
                else:
                    cA1, cA2 = A1, A2
                ts = min(len(s_idx), int(rng.integers(1, 5)))
                tk = min(len(k_idx), 23 - ts)
                nz2 = np.concatenate([rng.choice(k_idx, tk, replace=False), rng.choice(s_idx, ts, replace=False)])
                r2 = solve_r2_q1(cA1, cA2, nz2)
                if r2 is not None and (best_mv is None or r2[0] < best_mv[0]):
                    best_mv = (r2[0], cA1, cA2, r2)
            if best_mv is not None and best_mv[0] <= sc:
                if best_mv[0] < sc: stall = 0
                else: stall += 1
                _, A1, A2, (sc, L0, B1, B2, q1_n) = best_mv
            else:
                stall += 1
            if stall >= 14:
                break
    print(f"Part 2 done in {time.time()-t2:.1f}s: rs={rs}, best_neg={best_r2_neg}, found={found_r2_r1 is not None}")

if __name__ == "__main__":
    main()
