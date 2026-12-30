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

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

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
    y_eq8 = (k_route == 8).astype(np.int64)
    y_eq9 = (k_route == 9).astype(np.int64)
    y_ge8 = (k_route >= 8).astype(np.int64)

    rng = np.random.default_rng(777)

    # === PART A: Search rank-1 fi separating k==9 (0) from k==8 (1) on x=1..63
    # while MINIMIZING k==7 rows in Half 1 (fi == 1)!! ===
    # Wait: fi == 1 on k==8 (51 rows) and fi == 0 on k==9 (12 rows).
    # Notice: if fi = L0 ^ (A & B), we want fi(x) == y_eq8(x) on all 63 rows of k>=8!
    # How to sample exact rank-1 fi on 63 rows (just like class_opt.one_product, PLUS minimizing k==7 in Half 1!):
    # On 63 rows, pick random A (mask of 31 bits).
    # Solve L0 ^ (A & B) == y_eq8 on the 63 rows: that's a linear system with 31 + 30 = 61 cols and 63 rows!
    # Probability of solution is ~1/4! And when it has a solution, check how many k==7 rows have fi == 1!
    sub63 = np.flatnonzero(k_route >= 8)
    sub7 = np.flatnonzero(k_route == 7)
    X63 = X_aug[sub63]
    y63 = y_eq8[sub63]
    y63_pk = pack(y63)
    base63 = [pack(X63[:, j]) for j in range(n + 1)]
    X7 = X_aug[sub7]

    print("=== PART A: SEARCHING RANK-1 fi (0 on k=9, 1 on k=8) MINIMIZING k=7 IN HALF 1 ===")
    good_fis = []
    # Also check flipped fi (1 on k=9, 0 on k=8) -> just flip L0 ^ 1! That's the same: we want extreme split (either very few k=7 with fi=1 OR very few with fi=0? No, Half 1 has 51 k=8 rows so we want VERY FEW k=7 in Half 1!)
    for tr in range(2500):
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X63, A)
        cols_fi = base63 + [pack(a63 & X63[:, j]) for j in range(1, n + 1)]
        sol = gf2_solve(cols_fi, y63_pk)
        if sol is None:
            continue
        L0 = sol & ((1 << (n + 1)) - 1)
        B = (sol >> (n + 1)) << 1
        # Evaluate on k==7
        fi7 = eval_mask(X7, L0) ^ (eval_mask(X7, A) & eval_mask(X7, B))
        n_h1_neg = int(fi7.sum())
        n_h0_neg = 192 - n_h1_neg
        good_fis.append((n_h1_neg, n_h0_neg, (L0, A, B)))
    good_fis.sort(key=lambda z: z[0])
    print(f"Found {len(good_fis)} exact rank-1 fi witnesses in {time.time()-t0:.1f}s")
    print("Top 10 smallest Half-1 (k=8 + neg) splits:")
    for nh1, nh0, m in good_fis[:10]:
        print(f"  Half1: 51 + {nh1} = {51+nh1} rows | Half0: 12 + {nh0} = {12+nh0} rows | masks={m}")

    # === PART B: CHECK HALF 1 COST (can Half 1 be RANK-1 (1 T + 1 T = 2 T) or RANK-2 (2 T + 1 T = 3 T)?!) ===
    print("\n=== PART B: CHECKING HALF 1 (k==8) COMPLEXITY ON TOP fi CANDIDATES ===")
    best_h1_sols = []
    for nh1, nh0, (L0, A, B) in good_fis[:25]:
        fi_all = eval_mask(X_aug, L0) ^ (eval_mask(X_aug, A) & eval_mask(X_aug, B))
        h1_idx = np.flatnonzero(fi_all == 1)
        X_h1 = X_aug[h1_idx]
        y_h1 = y_eq8[h1_idx]
        base_h1 = [pack(X_h1[:, j]) for j in range(n + 1)]
        yh1_pk = pack(y_h1)
        # Check rank-1 quadratic directly on Half 1 (only 1 T for quad + 1 T for ccx(e1, h, ...) = 2 T!)
        r1 = None
        if len(h1_idx) <= 78:
            for tr in range(100):
                L1 = int(rng.integers(1, 1 << (n + 1)))
                v1 = eval_mask(X_h1, L1)
                sol = gf2_solve(base_h1 + [pack(v1 & X_h1[:, j]) for j in range(1, n + 1)], yh1_pk)
                if sol is not None:
                    r1 = (L1, sol)
                    break
        # Check rank-2 quadratic directly on Half 1 (2 T for quad + 1 T for ccx(e1, h, ...) = 3 T!)
        r2 = None
        if r1 is None:
            for tr in range(120):
                L1 = int(rng.integers(1, 1 << (n + 1)))
                L2 = int(rng.integers(1, 1 << (n + 1)))
                v1 = eval_mask(X_h1, L1)
                v2 = eval_mask(X_h1, L2)
                sol = gf2_solve(
                    base_h1
                    + [pack(v1 & X_h1[:, j]) for j in range(1, n + 1)]
                    + [pack(v2 & X_h1[:, j]) for j in range(1, n + 1)],
                    yh1_pk,
                )
                if sol is not None:
                    r2 = (L1, L2, sol, tr)
                    break
        if r1 is not None or r2 is not None:
            print(f"  >>> Half1 ({len(h1_idx)} rows, {nh1} neg): rank-1={r1 is not None}, rank-2={r2 is not None} (tr={r2[3] if r2 else 0})")
            best_h1_sols.append((nh1, nh0, (L0, A, B), r1, r2))
            if len(best_h1_sols) >= 8:
                break

    # === PART C: CHECK HALF 0 COST (k==9: ONLY 12 POS ROWS!!) ON THOSE fi CANDIDATES ===
    print("\n=== PART C: CHECKING HALF 0 (k==9, 12 POS ROWS!) COMPLEXITY ===")
    # Precompute 19-dim nullspace of k==9 (all hyperplanes = 1 on all 12 rows of k==9!)
    ns9 = gf2_nullspace(X_aug[k_route == 9])
    d9 = len(ns9)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def check_half0(h0_neg_idx, label):
        # All 2^19 hyperplanes containing k==9, evaluated on h0_neg_idx (<= 160 rows!)
        B9 = np.array([eval_mask(X_aug[h0_neg_idx], m) for m in ns9], dtype=np.int64)
        n_neg = len(h0_neg_idx)
        n_words = (n_neg + 63) // 64
        B9_u64 = np.zeros((d9, n_words), dtype=np.uint64)
        for i in range(d9):
            v = pack(B9[i])
            for w_i in range(n_words):
                B9_u64[i, w_i] = (v >> (64 * w_i)) & ((1 << 64) - 1)
        V = np.zeros((1, n_words), dtype=np.uint64)
        for i in range(d9):
            V = np.vstack([V, V ^ B9_u64[i]])
        wt = lut[V.view(np.uint8)].sum(axis=1)
        best1 = int(wt.argmax())
        # Can 2 hyperplanes H1 & H2 kill ALL n_neg rows?! (ONLY 1.0 T for H1&H2 + 1.0 T for e0&h -> g = 2.0 T TOTAL!!)
        # Check! For top 3000 hyperplanes, check pairwise OR == n_neg!
        # Even better: check if ANY H1 kills >= n_neg - 19 -> then remaining <= 19 neg rows + 12 pos = <= 31 rows -> H2 kills ALL!!
        # Wait: for each of top 2000 H1, check if ANY vector in V covers its uncovered bits (just check if linear system on surviving rows is solvable -> instant!)
        top_idx = np.argsort(wt)[-1500:]
        found_2h = None
        best_rem2 = n_neg
        best_pair2 = None
        for idx1 in reversed(top_idx[-300:]):
            m1 = 1
            for bi, bv in enumerate(ns9):
                if (idx1 >> bi) & 1:
                    m1 ^= bv
            surv_neg = h0_neg_idx[eval_mask(X_aug[h0_neg_idx], m1) == 1]
            # Wait: check if a SINGLE hyperplane H2 kills ALL surv_neg!
            surv_all = np.concatenate([np.flatnonzero(k_route == 9), surv_neg])
            sol2 = gf2_solve([pack(X_aug[surv_all, j]) for j in range(n + 1)], pack(y_eq9[surv_all]))
            if sol2 is not None:
                found_2h = (m1, sol2, len(surv_neg))
                break
            # Otherwise check if a rank-1 quadratic on surv_all separates k==9 (ONLY 1 T for H1 + 1 T for quad... wait: H1 & Q1 = 2 T!)
        # Also check pairwise OR on top 1500 to see min surviving neg after 2 hyperplanes!
        Vt = V[top_idx]
        for i in range(len(top_idx)):
            ors = Vt[i] | Vt[i+1:]
            if len(ors) == 0:
                continue
            w2 = lut[ors.view(np.uint8)].sum(axis=1)
            mx = int(w2.max())
            rem = n_neg - mx
            if rem < best_rem2:
                best_rem2 = rem
                j = int(w2.argmax())
                best_pair2 = (int(top_idx[i]), int(top_idx[i + 1 + j]))
                if rem == 0:
                    break
        print(f"  {label} ({n_neg} neg): best 1-H kills {wt[best1]}/{n_neg} (rem {n_neg-wt[best1]}), exact 2-H={found_2h is not None}, best 2-H rem={best_rem2} neg!")
        if found_2h is not None:
            print(f"    >>> HOLY GRAIL!! EXACT 2-HYPERPLANE [k==9] = H1 & H2 (1 T + 1 T = 2.0 T FOR HALF 0!!) {found_2h}")
        elif best_rem2 <= 18:
            # Check if 3rd hyperplane kills all remaining!
            m1 = 1
            m2 = 1
            for bi, bv in enumerate(ns9):
                if (best_pair2[0] >> bi) & 1: m1 ^= bv
                if (best_pair2[1] >> bi) & 1: m2 ^= bv
            surv_neg = h0_neg_idx[(eval_mask(X_aug[h0_neg_idx], m1) & eval_mask(X_aug[h0_neg_idx], m2)) == 1]
            surv_all = np.concatenate([np.flatnonzero(k_route == 9), surv_neg])
            sol3 = gf2_solve([pack(X_aug[surv_all, j]) for j in range(n + 1)], pack(y_eq9[surv_all]))
            print(f"    3-H (H1 & H2 & H3) on {len(surv_all)} rows exact? {sol3 is not None}! (m1={m1}, m2={m2}, m3={sol3})")
        # ALSO CHECK: Can Half 0 be a SINGLE RANK-1 QUADRATIC (1 T!) or ZERO-LEAF + RANK-1 (2 T!) or RANK-2 QUADRATIC (2 T!)??
        h0_all = np.concatenate([np.flatnonzero(k_route == 9), h0_neg_idx])
        # Check zero-leaf (w2_0 == 1 on all k==9 -> kills up to wt[best1] neg rows -> leaves 12 + (n_neg - wt[best1]) rows!)
        # Wait: if n_neg - wt[best1] <= 55, then 12 + 55 = 67 rows -> RANK-1 QUADRATIC on 67 rows (61 params)!!
        # Let's test rank-1 quadratic on the top 30 single hyperplanes!!
        found_1h_r1 = None
        for idx1 in reversed(top_idx[-40:]):
            m1 = 1
            for bi, bv in enumerate(ns9):
                if (idx1 >> bi) & 1: m1 ^= bv
            surv_neg = h0_neg_idx[eval_mask(X_aug[h0_neg_idx], m1) == 1]
            surv_all = np.concatenate([np.flatnonzero(k_route == 9), surv_neg])
            if len(surv_all) > 72:
                continue
            X_s = X_aug[surv_all]
            y_s = y_eq9[surv_all]
            b_s = [pack(X_s[:, j]) for j in range(n + 1)]
            ys_pk = pack(y_s)
            for tr in range(80):
                L1 = int(rng.integers(1, 1 << (n + 1)))
                v1 = eval_mask(X_s, L1)
                sol = gf2_solve(b_s + [pack(v1 & X_s[:, j]) for j in range(1, n + 1)], ys_pk)
                if sol is not None:
                    found_1h_r1 = (m1, L1, sol, len(surv_all))
                    break
            if found_1h_r1 is not None:
                break
        print(f"    1-H + rank-1 quad (H1 & Q1 = 2 T + 1 T = 3.0 T) exact? {found_1h_r1 is not None} {f'(rows={found_1h_r1[3]})' if found_1h_r1 else ''}")

    # First check ALL 243 neg rows (no fi needed for k==9!)
    check_half0(np.flatnonzero(k_route != 9), "ALL-255 (no fi)")
    for nh1, nh0, masks, r1, r2 in best_h1_sols[:4]:
        fi_all = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
        h0_neg = np.flatnonzero((fi_all == 0) & (k_route != 9))
        check_half0(h0_neg, f"Half0(fi nh1={nh1}, nh0={nh0})")

    # === PART D: CHECK LINEAR SPLIT (0 T for aux_i!!) — Wait: can a LINEAR form split k==9 from ALL OR MOST of k==8?! ===
    # Wait: if we don't even use fi (0 T!), just a LINEAR form L that is 0 on all 12 k==9 rows (from ns9!!)!
    # Check how many of the 51 k==8 rows have L == 1!!
    print("\n=== PART D: CAN A *LINEAR* FORM L (0 T!!) SEPARATE k==9 FROM k==8?! ===")
    B9_k8 = np.array([eval_mask(X_aug[k_route == 8], m) for m in ns9], dtype=np.int64)
    B9_k8_u64 = np.array([pack(B9_k8[i]) for i in range(d9)], dtype=np.uint64)
    V8 = np.zeros(1, dtype=np.uint64)
    for i in range(d9):
        V8 = np.concatenate([V8, V8 ^ B9_k8_u64[i]])
    wt8 = lut[V8.view(np.uint8).reshape(-1, 8)].sum(axis=1)
    mx8 = int(wt8.max())
    print(f"Max k==8 rows with L==1 while L==0 on ALL 12 k==9 rows: {mx8}/51 (count achieving max: {int(np.sum(wt8==mx8))})")
    print(f"Total elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
