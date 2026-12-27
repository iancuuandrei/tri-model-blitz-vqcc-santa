# SPDX-License-Identifier: Apache-2.0
"""Quantitative design-space audit for FeMoCo76o113e (11, 127, 37) brot=7."""
import math
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

A = 1473
n = 11
lam = 46.925204247
sp = SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=10, beta=7)
T_heur = int(sp.outer_state_prep() + sp.inner_state_prep() + sp.givens_rotations())
pers_h = int(sp.outer_state_prep_qubit_cost()["persistent"] + sp.inner_state_prep_qubit_cost()["persistent"])
temp_h = int(max(sp.outer_state_prep_qubit_cost()["temporary"], sp.inner_state_prep_qubit_cost()["temporary"]))


def score(J, ccx_pass, lam_v=lam):
    Q = pers_h + 7 * J + temp_h
    return lam_v * Q * (T_heur + 2.0 * ccx_pass) / 1e6


print("=== 1. EXACT SHANNON LB (m=6J active bits) ===")
for J in range(5, 14):
    K = math.ceil(75 / J)
    m6 = 6 * J
    b6 = 2 * n + m6
    x6 = (math.sqrt(b6 * b6 + 4 * (A - n - 1) * m6) - b6) / 2.0
    tot6 = K * x6
    print(
        f"J={J:2d} (K={K:2d}, free128={128-11-7*J:2d}, Q={pers_h+7*J+temp_h:3d}): "
        f"x_LB(6J)={x6:6.1f}/k -> {tot6:6.1f} CCX ({score(J, tot6):6.2f}M) | "
        f"1.15x={tot6*1.15:6.1f} ({score(J, tot6*1.15):6.2f}M) | "
        f"1.25x={tot6*1.25:6.1f} ({score(J, tot6*1.25):6.2f}M)"
    )

print("\n=== 2. SPLIT (H x M) PAIRED-PLANE BOUNDS & STEERABILITY (ZERO WORD CONTROLS) ===")
for J in (5, 6, 7, 8, 9, 10, 11, 12):
    K = math.ceil(75 / J)
    m = 6 * J
    free128 = 128 - 11 - 7 * J
    rows_out = []
    for M in (4, 6, 8, 9, 10, 12, 16, 20, 24, 32):
        H = math.ceil(A / M)
        L = M - 1
        H_mix = H - 1 - (1 if A % M == 1 else 0)
        n_hi = math.ceil(math.log2(H))
        n_lo = math.ceil(math.log2(M))
        is_pow2 = (M & (M - 1)) == 0
        c_low = (M - 1 - n_lo) if is_pow2 else (M - 1 - n_lo + 7)
        c_hi = H - (1 + n_hi)
        nullity = max(0, L * m - H_mix)
        w_info = (H_mix * L * m) / (2 * H_mix + 2 * L + m - 3)
        d_q = min(nullity, L - 2 + m // 2)
        w_pp = math.ceil((L * m - d_q) / 2)
        # Note: in multi-block low4 (like dictionary.py blocks of b=7..8), d_q per block is smaller!
        # Let's also compute blocked-7 W_pp for M=16:
        w_pp_blk = 0
        if M == 16:
            rem = m
            while rem > 0:
                bk = min(rem, 7)
                null_bk = max(0, 15 * bk - H_mix)
                d_bk = min(null_bk, 15 - 2 + bk // 2)
                if (15 * bk - d_bk) % 2:
                    d_bk -= 1
                w_pp_blk += (15 * bk - d_bk) // 2
                rem -= bk
        # Also compute 1-slice / 2-slice / 3-slice peel? Wait, peel is for static high cache.
        d_cache = free128 - ((M - 1 - n_lo) + 1) + (1 + n_hi)
        margin = 2 * d_cache - H
        tot_pp = c_low + c_hi + w_pp
        if is_pow2 or M in (9, 10, 12):
            rows_out.append((tot_pp, M, H, c_low, c_hi, w_info, w_pp, w_pp_blk, d_cache, margin))
    print(f"\nJ={J:2d} (K={K:2d}, m={m:2d}, free128={free128:2d}, Q={pers_h+7*J+temp_h:3d}):")
    for tot_pp, M, H, c_low, c_hi, w_info, w_pp, w_pp_blk, d_cache, margin in sorted(rows_out):
        s_info = score(J, K * (c_low + c_hi + w_info))
        s_pp = score(J, K * tot_pp)
        blk_txt = f" (blk7={w_pp_blk} -> {score(J, K*(c_low+c_hi+w_pp_blk)):.2f}M)" if w_pp_blk else ""
        print(
            f"  M={M:2d} (H={H:3d}): low={c_low:2d}, hi={c_hi:3d} | "
            f"W_info={w_info:5.1f}->{s_info:6.2f}M | W_pp={w_pp:3d} (tot={tot_pp:3d}->{s_pp:6.2f}M){blk_txt} | "
            f"d_cache={d_cache:2d}, 2d-H={margin:+4d}"
        )

print("\n=== 3. CHECKING ACTUAL RANK / ENTROPY / DON'T-CARE / BIT-LEVEL STRUCTURE OF PRIMARY vs PRUNED ===")
for label, pth in [
    ("primary", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
    ("pruned", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission_11_127_37_pruned.npz"),
]:
    d = np.load(pth)
    aw = d["angle_words"].astype(np.int64)
    # Check per-bit rank of full table (1473, 75)
    print(f"\n[{label}] Per-bit GF(2) ranks over 1473 rows (incl. const+11 addr):")
    addrs = np.arange(A, dtype=np.int64)
    lin_cols = np.column_stack([np.ones(A, dtype=np.uint8)] + [((addrs >> b) & 1).astype(np.uint8) for b in range(11)])
    # Also check how many words are 0 in rows 0..75 (one-body) vs 76..1472 (two-body)
    print(f"  One-body zeros: {(aw[:76]==0).sum()}/{76*75}, Two-body zeros: {(aw[76:]==0).sum()}/{1397*75}")
    # Check bit entropy per column across 75 angles
    ent = []
    for j in range(75):
        vals, cnts = np.unique(aw[:, j], return_counts=True)
        pr = cnts / A
        ent.append(-np.sum(pr * np.log2(pr)))
    print(f"  Word entropy min/med/max/sum: {min(ent):.3f}/{np.median(ent):.3f}/{max(ent):.3f}/{sum(ent):.2f} (vs 75*6=450)")
    # Check if any words have low Hamming weight or near-zero bits!
    low_ent_cols = [(j, ent[j], int((aw[:, j] == 0).sum())) for j in range(75) if ent[j] < 5.5]
    print(f"  Columns with entropy < 5.5 bits ({len(low_ent_cols)}): {[(j, round(e,2), z) for j,e,z in low_ent_cols[:15]]}")
    # Check pairwise XOR between consecutive angles or any angles!
    # Specifically, for each pair (i, j) of angles, check if b0..b5 have low-weight XOR
    b6_all = np.stack([(aw[:, j] >> b) & 1 for j in range(75) for b in range(6)], axis=1).astype(np.uint8) # (1473, 450)
    # Compute pairwise correlation / hamming weight of XOR between columns (450x450)
    # Use float matmul for fast Hamming distance!
    X = b6_all.astype(np.float32)
    dots = X.T @ X
    wts = X.sum(axis=0)
    xor_wts = wts[:, None] + wts[None, :] - 2 * dots
    np.fill_diagonal(xor_wts, 9999)
    min_xor = np.minimum(xor_wts, A - xor_wts)
    print(f"  Min pairwise XOR/XNOR distance among all 450 active bits: {int(min_xor.min())} / {A}")
    # Top 10 closest pairs
    idx = np.argsort(min_xor.ravel())[:10]
    pairs_close = [(int(i // 450), int(i % 450), int(min_xor.ravel()[i])) for i in idx[::2]]
    print(f"  Closest active bit pairs (colA, colB, min_dist): {pairs_close}")
