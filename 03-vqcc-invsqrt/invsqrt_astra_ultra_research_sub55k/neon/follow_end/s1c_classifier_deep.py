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

def find_stump_rank1(X_aug, y, n, rng, max_w2_trials=400, max_r1_trials=60, label=""):
    """
    Search for a 2-T stump: f(x) = L0_base(x) ^ (w2(x) & (L0 ^ (La & Lb)))
    Wait: on w2 == 0, f(x) == L0_base(x) (affine leaf!).
    On w2 == 1, f(x) ^ L0_base(x) == L0 ^ (La & Lb) (rank-1 quadratic!).
    To maximize feasibility of BOTH halves:
    - Pick L0_base FIRST, let D = {x : L0_base(x) != y(x)}!
      No, for L0_base to agree on w2 == 0, we need w2 == 1 on ALL of D!
      Wait: if |D| <= n (30!), then the affine space {w2 : w2 == 1 on D} is NON-EMPTY!!
      Wait: how can |D| <= n? Only if L0_base agrees with y on >= (m - n) rows!
      OR pick w2 FIRST so |{w2 == 0}| <= 45, and check if y is affine on {w2 == 0} (requires |{w2==0}| <= 31 OR lucky dependency!)
      WAIT: let's check BOTH!
      Wait: what if |{w2 == 0}| is ~45-55? For random w2, prob that y is affine on {w2==0} is 2^{-(count - 31)}!
      To make {w2 == 0} have <= 35 rows, pick w2 biased! Even better: pick ANY 30 rows S of X_aug, solve L0_base == y on S!
      Wait: if S has 30 rows, L0_base agrees with y on S (~30 rows) + ~50% of the other (m-30) rows = 30 + (m-30)/2!
      For m = 122: 30 + 46 = 76 agreement rows, 46 disagreement rows (46 > 31).
      WAIT: let's inspect how FOLD_K's PRE_STUMP_H1 did it on 102 rows in 25 dims!!
    """
    m = len(y)
    # Method 1: Pick random linear w2 (or low-weight w2 on X_aug), check if affine on w2==0 AND rank-1 on w2==1!
    # Wait: if w2==0 has <= 36 rows, prob affine is >= 2^-5 = 1/32!
    # How to find w2 with SMALL |{w2 == 0}| (say 30..45 rows) or SMALL |{w2 == 1}| (say 55..70 rows)?
    # On m = 122 rows, a random w2 has Binomial(122, 0.5) -> std = 5.5 -> 3.5 sigma gives 42 rows!
    # Wait: if w2 == 0 has 42 rows and w2 == 1 has 80 rows, 80 > 61 (too big for rank-1)!
    # AHAHA!! You NEED w2 == 0 to have ~55-65 rows AND w2 == 1 to have ~55-65 rows, AND L0_base == y on ALL 55-65 rows of w2 == 0!!
    # HOW DID FOLD_K GET L0_base == y ON 46 ROWS IN 25 DIMS?!
    # Because on Half 1 (m=102), 51 rows are k=8 (y=1) and 51 rows are k=7 (y=0)!
    # If w2 == 0 contains MOSTLY y==0 (or y==1) — specifically if w2==0 is a ZERO LEAF (y==0 on ALL of w2==0), then L0_base = 0 works on ALL 46 rows regardless of dimension!!
    # OR if w2==0 contains ALL y==1 (a ONE LEAF), L0_base = 1 works on ALL 46 rows!!
    # OR if L0_base is a linear form agreeing on 65+ rows, AND w2 == 1 on ALL disagreement rows?!
    # Let's test ZERO-LEAF, ONE-LEAF, AND AFFINE-LEAF!
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    print(f"  [{label}] m={m} (pos={len(pos_idx)}, neg={len(neg_idx)})")
    # Try finding w2 with small |{w2 == 1}| containing ALL pos_idx (zero leaf on w2==0):
    # Wait: only exists if pos_idx has affine rank <= n (30)!
    # Check affine rank of pos_idx and neg_idx!
    ns_pos = gf2_nullspace(X_aug[pos_idx])
    ns_neg = gf2_nullspace(X_aug[neg_idx])
    print(f"    nullspace dim: pos={len(ns_pos)}, neg={len(ns_neg)}")
    # Test zero-leaf if ns_pos non-empty:
    if ns_pos:
        best_sz = m
        best_w2 = None
        for _ in range(max_w2_trials):
            c_bits = int(rng.integers(1, 1 << len(ns_pos)))
            w2 = 1
            for bi, bv in enumerate(ns_pos):
                if (c_bits >> bi) & 1:
                    w2 ^= bv
            cnt = int(eval_mask(X_aug, w2).sum())
            if cnt < best_sz:
                best_sz = cnt
                best_w2 = w2
        print(f"    zero-leaf best w2 leaves {best_sz} rows (need <= ~65 for rank-1 Q)")
        if best_sz <= 72:
            sub = np.flatnonzero(eval_mask(X_aug, best_w2) == 1)
            Xs = X_aug[sub]; ys = y[sub]
            bs = [pack(Xs[:, j]) for j in range(n + 1)]; ypk = pack(ys)
            for tr in range(max_r1_trials):
                La = int(rng.integers(1, 1 << (n + 1)))
                va = eval_mask(Xs, La)
                sol = gf2_solve(bs + [pack(va & Xs[:, j]) for j in range(1, n + 1)], ypk)
                if sol is not None:
                    print(f"    >>> ZERO-LEAF + RANK-1 FOUND!! w2={best_w2}, La={La}, rows={best_sz} (tr={tr})")
                    return ("zero", best_w2, La, sol)
    # Test one-leaf if ns_neg non-empty:
    if ns_neg:
        best_sz = m
        best_w2 = None
        for _ in range(max_w2_trials):
            c_bits = int(rng.integers(1, 1 << len(ns_neg)))
            w2 = 1
            for bi, bv in enumerate(ns_neg):
                if (c_bits >> bi) & 1:
                    w2 ^= bv
            cnt = int(eval_mask(X_aug, w2).sum())
            if cnt < best_sz:
                best_sz = cnt
                best_w2 = w2
        print(f"    one-leaf best w2 leaves {best_sz} rows")

    # Test AFFINE-LEAF (pick L0_base with <= n disagreement rows? Or check best disagreement count!)
    # How to find L0_base with VERY FEW disagreement rows on (X_aug, y)?
    # Start from random 29 rows, solve L0_base == y on them (exact!), compute disagreement set D!
    # If |D| <= 30, then ns(X_aug[D]) is NON-EMPTY -> pick w2 == 1 on ALL D minimizing |{w2 == 1}|!!
    # EVEN BETTER: hill-climb / sample L0_base to minimize |D|!
    best_d = m
    best_l0_stump = None
    for tr in range(max_w2_trials):
        # Sample 30 independent rows and solve L0_base == y on them!
        perm = rng.permutation(m)
        pick = perm[:30]
        Xp = X_aug[pick]
        sol = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(y[pick]))
        if sol is None:
            continue
        dis = eval_mask(X_aug, sol) ^ y
        dc = int(dis.sum())
        if dc > m // 2:
            sol ^= 1
            dis ^= 1
            dc = m - dc
        if dc < best_d:
            best_d = dc
        if dc <= n:  # <= 30 disagreement rows!!
            D_idx = np.flatnonzero(dis == 1)
            A_idx = np.flatnonzero(dis == 0)
            ns_D = gf2_nullspace(X_aug[D_idx])
            if not ns_D:
                continue
            # Minimize |{x in A_idx : w2(x) == 1}| where w2 = 1 ^ lin_comb(ns_D)
            B_A = np.array([eval_mask(X_aug[A_idx], mv) for mv in ns_D], dtype=np.int64)
            best_rem = m
            best_w2 = None
            for _ in range(60):
                cb = int(rng.integers(1, 1 << len(ns_D)))
                v_a = np.ones(len(A_idx), dtype=np.int64)
                w2 = 1
                for bi in range(len(ns_D)):
                    if (cb >> bi) & 1:
                        v_a ^= B_A[bi]
                        w2 ^= ns_D[bi]
                tot = dc + int(v_a.sum())
                if tot < best_rem:
                    best_rem = tot
                    best_w2 = w2
            if best_rem <= 68:
                sub = np.flatnonzero(eval_mask(X_aug, best_w2) == 1)
                Xs = X_aug[sub]; ys = dis[sub]
                bs = [pack(Xs[:, j]) for j in range(n + 1)]; ypk = pack(ys)
                for rtr in range(max_r1_trials):
                    La = int(rng.integers(1, 1 << (n + 1)))
                    va = eval_mask(Xs, La)
                    qsol = gf2_solve(bs + [pack(va & Xs[:, j]) for j in range(1, n + 1)], ypk)
                    if qsol is not None:
                        print(f"    >>> AFFINE-LEAF + RANK-1 FOUND!! |D|={dc}, w2==1 rows={best_rem}, L0_base={sol}, w2={best_w2}, La={La} (tr={tr},{rtr})!!")
                        return ("affine", sol, best_w2, La, qsol, best_rem)
            if best_l0_stump is None or best_rem < best_l0_stump[0]:
                best_l0_stump = (best_rem, dc, sol, best_w2)
    print(f"    affine-leaf: min |D|={best_d}, best w2==1 size={best_l0_stump[0] if best_l0_stump else None}")
    return None

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128

    # First inspect FOLD_K's PRE_STUMP_H1 so we understand its exact parameters!
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
    fi_pre = SC.projection(pre, SC._fi_from_masks(len(pre), SC.PRE_FI))
    h1_pre = np.flatnonzero(fi_pre == 1)
    l0_p, w2_p, la_p = SC.PRE_STUMP_H1
    dis_p = eval_mask(X_pre[h1_pre], l0_p) ^ (k_route[h1_pre] == 8).astype(np.int64)
    w2_v = eval_mask(X_pre[h1_pre], w2_p)
    print(f"FOLD_K PRE_STUMP_H1 check: Half1={len(h1_pre)} rows (25 vars), |dis(L0_base)|={int(dis_p.sum())}, |w2==0|={int(np.sum(w2_v==0))}, |w2==1|={int(np.sum(w2_v==1))}")

    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)  # 30
    X_aug = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    y_ge8 = (k_route >= 8).astype(np.int64)
    y_eq8 = (k_route == 8).astype(np.int64)
    y_eq9 = (k_route == 9).astype(np.int64)
    rng = np.random.default_rng(2026)

    # === EXPERIMENT 1: DROP-IN 2-T STUMP FOR BASELINE q2 (on POST_Q1's 128 survivors!! -1.0 T INSTANTLY!) ===
    print("\n=== EXP 1: DROP-IN 2-T STUMP FOR BASELINE q2 (POST_Q1 128 survivors) ===")
    q1_v = SC.projection(post, SC._fi_from_masks(n, SC.POST_Q1))
    s_idx = np.flatnonzero(q1_v == 1)
    res_q2 = find_stump_rank1(X_aug[s_idx], y_ge8[s_idx], n, rng, max_w2_trials=3000, max_r1_trials=80, label="POST_Q1(128)")

    # === EXPERIMENT 2: SPLIT TREE ON POST (30 wires) — BOTH HALF 0 (k==9) AND HALF 1 (k==8)!! ===
    print("\n=== EXP 2: SPLIT TREE ON POST (30 wires) ===")
    # Search for a rank-1 fi (0 on k=9, 1 on k=8) with SMALL Half 1 (<= 115 rows!)
    sub63 = np.flatnonzero(k_route >= 8)
    sub7 = np.flatnonzero(k_route == 7)
    X63 = X_aug[sub63]; y63_pk = pack(y_eq8[sub63])
    base63 = [pack(X63[:, j]) for j in range(n + 1)]
    X7 = X_aug[sub7]
    fis = []
    for tr in range(8000):
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X63, A)
        sol = gf2_solve(base63 + [pack(a63 & X63[:, j]) for j in range(1, n + 1)], y63_pk)
        if sol is None:
            continue
        L0 = sol & ((1 << (n + 1)) - 1)
        B = (sol >> (n + 1)) << 1
        fi7 = eval_mask(X7, L0) ^ (eval_mask(X7, A) & eval_mask(X7, B))
        nh1 = int(fi7.sum())
        if nh1 <= 78:
            fis.append((nh1, (L0, A, B)))
    fis.sort(key=lambda z: z[0])
    print(f"Found {len(fis)} fi with Half1 neg <= 78; best Half1 total = {51 + fis[0][0] if fis else None} rows")
    for nh1, masks in fis[:5]:
        fi_all = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
        h1_idx = np.flatnonzero(fi_all == 1)
        h0_idx = np.flatnonzero(fi_all == 0)
        print(f"\nTesting fi masks={masks}: Half1={len(h1_idx)}, Half0={len(h0_idx)}")
        res_h1 = find_stump_rank1(X_aug[h1_idx], y_eq8[h1_idx], n, rng, max_w2_trials=2500, max_r1_trials=80, label=f"Half1({len(h1_idx)})")
        res_h0 = find_stump_rank1(X_aug[h0_idx], y_eq9[h0_idx], n, rng, max_w2_trials=500, max_r1_trials=80, label=f"Half0({len(h0_idx)})")
        if res_h1 is not None and res_h0 is not None:
            print(">>> FULL SPLIT TREE FOUND ON POST!!")
            break

    print(f"\nElapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
