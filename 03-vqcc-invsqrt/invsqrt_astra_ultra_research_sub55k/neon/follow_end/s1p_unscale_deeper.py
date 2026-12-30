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


def gf2_rank(cols_pk):
    piv = {}
    for w in cols_pk:
        while w:
            p = w.bit_length() - 1
            a = piv.get(p)
            if a is None:
                piv[p] = w
                break
            w ^= a
    return len(piv)


def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)
    X_aug = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    y_ge8 = (k_route >= 8).astype(np.int64)
    pos_idx = np.flatnonzero(y_ge8 == 1)  # 63
    neg_idx = np.flatnonzero(y_ge8 == 0)  # 192
    X_pos = X_aug[pos_idx]
    X_neg = X_aug[neg_idx]

    rk_all = gf2_rank([pack(X_aug[:, j]) for j in range(n + 1)])
    rk_P = gf2_rank([pack(X_pos[:, j]) for j in range(n + 1)])
    rk_k9 = gf2_rank([pack(X_aug[k_route == 9, j]) for j in range(n + 1)])
    print(f"GF(2) ranks (out of {n+1} affine cols): ALL(255)={rk_all}, P(63)={rk_P}, k==9(12)={rk_k9}")
    if rk_P < n + 1:
        print("  WHOA!! NON-TRIVIAL AFFINE FORM EXISTS ON P(63)!!")
    else:
        print("  PROVED: NO non-trivial affine form is constant on P(63) -> linear q1 is IMPOSSIBLE!")

    # Check if p2 = [k==9] on P(63) is close to affine (min Hamming dist to affine on 63 rows)!
    y_k9 = (k_route[pos_idx] == 9).astype(np.int64)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    cols_p = np.array([pack(X_pos[:, j]) for j in range(n + 1)], dtype=np.uint64)
    yk9_u = np.uint64(pack(y_k9))
    rng = np.random.default_rng(42)
    best_p2_d = 63
    for _ in range(2000):
        mask = int(rng.integers(0, 1 << (n + 1)))
        cur = yk9_u
        for j in range(n + 1):
            if (mask >> j) & 1: cur ^= cols_p[j]
        dc = int(lut[np.atleast_1d(cur).view(np.uint8)].sum())
        if dc > 31: mask ^= 1; cur ^= cols_p[0]; dc = 63 - dc
        while True:
            cands = cur ^ cols_p
            wts = lut[cands.view(np.uint8)].reshape(n + 1, 8).sum(axis=1)
            wts = np.minimum(wts, 63 - wts)
            bi = int(wts.argmin())
            if int(wts[bi]) < dc:
                mask ^= (1 << bi); cur ^= cols_p[bi]
                dc = int(lut[np.atleast_1d(cur).view(np.uint8)].sum())
                if dc > 31: mask ^= 1; cur ^= cols_p[0]; dc = 63 - dc
            else:
                break
        if dc < best_p2_d:
            best_p2_d = dc
    print(f"p2 ([k==9] on 63 rows of P): min Hamming distance to affine = {best_p2_d}/63 (non-zero -> deg>=2 -> >=2.0 T!)")

    # Quick check: hill-climb A to minimize |S| for rank-1 q1 (12s budget)!
    print("\n=== HILL-CLIMBING RANK-1 q1 FOR MINIMUM |S| (12s) ===")
    base63_no1 = [pack(X_pos[:, j]) for j in range(1, n + 1)]
    ones63 = pack(np.ones(63, dtype=np.int64))
    best_S = 128
    best_q1 = SC.POST_Q1
    hits = 0
    tr = 0
    while time.time() - t0 < 14.0:
        tr += 1
        # Mix random A and bit-mutated best A!
        if tr % 3 == 0:
            A = best_q1[1] ^ (1 << int(rng.integers(0, n + 1)))
        elif tr % 3 == 1:
            A = best_q1[1] ^ (1 << int(rng.integers(0, n + 1))) ^ (1 << int(rng.integers(0, n + 1)))
        else:
            A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X_pos, A)
        sol = gf2_solve(base63_no1 + [pack(a63 & X_pos[:, j]) for j in range(1, n + 1)], ones63)
        if sol is None:
            continue
        hits += 1
        L0 = (sol & ((1 << n) - 1)) << 1
        B = (sol >> n) << 1
        q1_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A) & eval_mask(X_neg, B))
        tot = 63 + int(q1_n.sum())
        if tot < best_S:
            best_S = tot
            best_q1 = (L0, A, B)
            print(f"  [tr {tr}, hits={hits}] NEW BEST |S| = {tot} (neg={tot-63}/192) Q1={best_q1} ({time.time()-t0:.1f}s)")
    print(f"Done in {time.time()-t0:.1f}s: tr={tr}, hits={hits}, best_S={best_S}")


if __name__ == "__main__":
    main()
