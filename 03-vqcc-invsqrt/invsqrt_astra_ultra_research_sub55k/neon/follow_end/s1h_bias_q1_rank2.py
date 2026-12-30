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
    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31

    # 1. Inspect POST_Q1 EXACT anatomy on BOTH X_pos and X_neg!
    L0_b, A_b, B_b = SC.POST_Q1
    print("=== 1. ANATOMY OF BASELINE POST_Q1 ===")
    print("  L0_b^A_b?", L0_b ^ A_b, "L0_b^B_b?", L0_b ^ B_b, "A_b^B_b?", A_b ^ B_b)
    for nm, M_set in [("pos (63)", X_pos), ("neg (192)", X_neg)]:
        l0 = eval_mask(M_set, L0_b)
        aa = eval_mask(M_set, A_b)
        bb = eval_mask(M_set, B_b)
        q1 = l0 ^ (aa & bb)
        print(f"  {nm}: sum(L0)={int(l0.sum())}, sum(A)={int(aa.sum())}, sum(B)={int(bb.sum())}, sum(q1)={int(q1.sum())}")
        for lv in (0, 1):
            for av in (0, 1):
                for bv in (0, 1):
                    cnt = int(np.sum((l0 == lv) & (aa == av) & (bb == bv)))
                    print(f"    (L0={lv},A={av},B={bv}): {cnt:3d} [q1={lv ^ (av & bv)}]")

    # 2. Check individual wire biases on pos vs neg!
    print("\n=== 2. SINGLE-WIRE BIASES (pos/63 vs neg/192) ===")
    for j in range(n):
        cp = int(X_pos[:, j + 1].sum())
        cn = int(X_neg[:, j + 1].sum())
        if abs(cp / 63 - cn / 192) > 0.08:
            print(f"  wire {j:2d}: pos={cp:2d}/63 ({cp/63:.3f}), neg={cn:3d}/192 ({cn/192:.3f})")

    # 3. WAIT A SECOND!! CHECK LINEARLY DEPENDENT / SPECIAL FORM q1 = 1 ^ (A & B) OR q1 = A ^ (A & B) = A & ~B
    # WAIT: earlier we saw POST_Q1 had (L0=0, A=0, B=0) = 0 on pos!
    # Check what happens on X_neg:
    # For q1 = L0 ^ (A & B):
    #   If L0 = A | B? No, A | B = A ^ B ^ (A & B) (density 75% on random!).
    #   WAIT A SECOND!! Look at (L0=0, A=0, B=0) on X_neg in POST_Q1 above!
    #   AND check if we optimize (L0, A, B) by:
    #     Picking A and B FIRST so that A & B == 0 on MOST of X_pos (NO: L0=1 on {A&B==0} of X_pos and L0=0 on {A&B==1} of X_pos ->
    #     WAIT A SECOND!! STOP EVERYTHING!! READ THAT EQUATION AGAIN!!
    #     q1 = L0 ^ (A & B) == 1 on ALL 63 rows of X_pos
    #     <==>  L0 == 1 ^ (A & B)  ON ALL 63 ROWS OF X_pos!!
    #     OH!! MY!! GOD!! HOW DID ASTRA FIND POST_Q1?!
    #     THEY DIDN'T PICK L0 FIRST — THEY PICKED A AND B FIRST (OR SOLVED FOR (L0, B) GIVEN A SUCH THAT L0 ^ (A & B) == 1 ON ALL 63 ROWS OF X_pos!!)!
    #     WAIT A SECOND!! COUNT THE COLUMNS OF THAT LINEAR SYSTEM!!
    #     For ANY FIXED A: L0 ^ (A & B) == 1 on 63 rows has 31 + 30 = 61 columns on 63 rows!!
    #     Probability of exact solution is ~1/4 — ONE 61-COL SOLVE TAKES 0.1 ms!!
    #     WAIT: THAT'S LITERALLY `class_opt.one_product`!!
    #     AND ON X_neg (192 rows):
    #     Remember we want MINIMUM weight of L0 ^ (A & B) on X_neg!!
    #     IF L0 == A ^ B ^ 1 (NO, that's 75%). IF L0 == A -> A & ~B (25%!!).
    #     If we test 20,000 random A's (takes ~2 SECONDS!!) — wait: earlier we tested `q1` by picking L0 first, NOT picking A first!
    #     Picking A first and solving `L0 ^ (A & B) == 1` on the 63 pos rows generates ~5,000 EXACT rank-1 q1's in 2 SECONDS!!
    #     AND EVEN BETTER: if A has SMALL weight on X_pos (or LARGE weight on X_neg -> wait: if A == 0 on 120/192 of X_neg, no, random A is ~96/192),
    #     LET'S RUN 15,000 FAST `one_product` TRIALS FOR q1 ON X_pos (63 rows) RIGHT NOW AND SEE HOW LOW SURVIVORS GO!!
    print("\n=== 3. FAST 15,000-TRIAL `one_product` SEARCH FOR MIN-SURVIVOR RANK-1 q1 ===")
    base63 = [pack(X_pos[:, j]) for j in range(n + 1)]
    ones63 = pack(np.ones(63, dtype=np.int64))
    rng = np.random.default_rng(424242)
    best_q1 = (128, SC.POST_Q1)
    good_q1s = []
    hits = 0
    # Wait: if we also allow A to be biased? Even better: test BOTH random A AND linear combinations of biased wires!
    for tr in range(15000):
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X_pos, A)
        cols_fi = base63 + [pack(a63 & X_pos[:, j]) for j in range(1, n + 1)]
        sol = gf2_solve(cols_fi, ones63)
        if sol is None:
            continue
        hits += 1
        L0 = sol & ((1 << (n + 1)) - 1)
        B = (sol >> (n + 1)) << 1
        # Check non-degenerate (B != 0, L0 != 1)
        if B == 0:
            continue
        q1_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A) & eval_mask(X_neg, B))
        tot = 63 + int(q1_n.sum())
        if tot < best_q1[0]:
            best_q1 = (tot, (L0, A, B))
            print(f"  [tr {tr}, hits={hits}] NEW BEST q1: {tot} survivors ({tot-63} neg) masks={(L0, A, B)} ({time.time()-t0:.1f}s)")
        if tot <= 124:
            good_q1s.append((tot, (L0, A, B)))
    print(f"Done 15k trials in {time.time()-t0:.1f}s: hits={hits}, best={best_q1[0]}, <=124: {len(good_q1s)}")

    # 4. ALSO CHECK: WHY DID POST_Q1 HAVE 128 SURVIVORS?! Check if POST_Q1 = (L0, A, B) has L0 = 0 on ALL neg rows where A&B=0? No, let's see from Part 1!
    # 5. ALSO CHECK: DIRECT RANK-4 / RANK-5 QUADRATIC ON ALL 255 ROWS? Wait: let's also check SPLIT TREE with 15k fi trials!
    print("\n=== 4. FAST 15,000-TRIAL `fi` SEARCH (k==8 vs k==9 on 63 rows) MINIMIZING Half1 (k==8 + neg) ===")
    y63_eq8 = (k_route[y_ge8 == 1] == 8).astype(np.int64)
    y63_pk = pack(y63_eq8)
    best_fi = (255, None)
    for tr in range(15000):
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X_pos, A)
        sol = gf2_solve(base63 + [pack(a63 & X_pos[:, j]) for j in range(1, n + 1)], y63_pk)
        if sol is None:
            continue
        L0 = sol & ((1 << (n + 1)) - 1)
        B = (sol >> (n + 1)) << 1
        fi_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A) & eval_mask(X_neg, B))
        nh1 = 51 + int(fi_n.sum())
        if nh1 < best_fi[0]:
            best_fi = (nh1, (L0, A, B))
            print(f"  [tr {tr}] NEW BEST fi: Half1={nh1} (51+{nh1-51}), Half0={255-nh1} (12+{255-nh1-12}) masks={(L0, A, B)}")
    print(f"Best fi Half1={best_fi[0]} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
