# SPDX-License-Identifier: Apache-2.0
"""Audit exact lossless degrees of freedom on submission.npz and pruned.npz:
  1. Dead-cell distribution per column & per batch.
  2. Exact lossless row permutation (within 0..75 and within each of 11 x 127 two-body groups)
     to test how many bits can be made 100% separable (M[h,l] == 0) on 3+8 (M=8) with ZERO accuracy change!
  3. Givens-tree topological reordering options.
"""
import numpy as np


def deadmask(w, tree):
    live = np.zeros((len(w), 76), bool)
    live[:, 0] = 1
    out = np.zeros_like(w, bool)
    for i, (a, b) in enumerate(tree):
        out[:, i] = ~live[:, a]
        live[:, b] = live[:, a] & (w[:, i] % 64 != 0)
        live[:, a] &= (w[:, i] % 64 != 32)
    return out


for label, pth in [
    ("primary", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
    ("pruned", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission_11_127_37_pruned.npz"),
]:
    d = np.load(pth)
    aw = d["angle_words"].astype(np.int64)
    E = d["tree_edges"]
    A = len(aw)
    dm = deadmask(aw, E)
    print(f"=== {label} ===")
    # Check dead cells in first 6 columns (B_0 for J=6) and last 6 columns!
    print("  Dead counts cols 0..11:", [int(dm[:, c].sum()) for c in range(12)])
    # Check 3-bit pattern balance across 12 groups (0..75, and 11 groups of 127) for bit 0 of cols (0,1,2)
    # Wait: in 3+8 (M=8), a group of 127 rows spans ~16 banks of 8!
    # Wait: group boundaries are: 0..75 (76 rows = 9*8 + 4), then 76..202 (starts at l=4!), etc.
    # Because 76 % 8 = 4 and 127 % 8 = 7, group boundaries cut across 8-row banks!
    # Even BETTER: if we pick ANY 3 bits (bA, bB, bC) from cols that have dead cells,
    # can we assign EVERY row inside its group so that (bA, bB, bC) == (a & 7) ^ bank_shift[a>>3]?
    # Let's check exact counts of (b0_c0, b0_c1, b0_c2) in each group (and check cols with MOST dead cells)!
    dead_per_col = dm.sum(axis=0)
    top_dead_cols = np.argsort(-dead_per_col)[:12]
    print("  Top 12 dead-cell cols:", [(int(c), int(dead_per_col[c])) for c in top_dead_cols])

    # Check which cols can appear in B_0 (zero in-degree in Givens DAG -> early topological position!)
    adj = {i: set() for i in range(75)}
    indeg = [0] * 75
    last_on_v = {}
    for i, (p, c) in enumerate(E):
        p, c = int(p), int(c)
        if p in last_on_v and last_on_v[p] not in adj:
            pass
        if p in last_on_v:
            if i not in adj[last_on_v[p]]:
                adj[last_on_v[p]].add(i); indeg[i] += 1
        if c in last_on_v:
            if i not in adj[last_on_v[c]]:
                adj[last_on_v[c]].add(i); indeg[i] += 1
        last_on_v[p] = i
        last_on_v[c] = i
    # Compute earliest topological batch (assuming J=6)
    earl = [0] * 75
    for i in range(75):
        for nxt in adj[i]:
            earl[nxt] = max(earl[nxt], earl[i] + 1)
    # Wait: in a Givens tree, can ANY edge be placed at index 0..5?
    # Edge 0 is (0, 32), which is the ONLY edge with indeg=0!
    print("  Edges with indeg==0:", [i for i in range(75) if indeg[i] == 0])
    print("  Edges with earl<=1:", [i for i in range(75) if earl[i] <= 1])
    print("  Edges with earl<=2:", [i for i in range(75) if earl[i] <= 2])

    # Check exact balance of 3 bits of col 0..5 across the 12 groups (with bank_shift[h] free!):
    # With bank_shift[h] in 0..7 free for each bank h, a bank h only needs 1 element of each of the 8 patterns
    # (000..111) — NO, wait: if bank_shift[h] is free, (x ^ shift) is STILL a bijection on {0..7},
    # so EVERY full bank of 8 MUST contain EXACTLY ONE row from each of the 8 patterns 000..111!
    # Check max deviation from N_g/8 across the 12 groups!
    groups = [(0, 76)] + [(76 + 127 * r, 76 + 127 * (r + 1)) for r in range(11)]
    for bits_spec, desc in [
        ([(0, 0), (1, 0), (2, 0)], "b0 of cols 0,1,2"),
        ([(0, 5), (1, 5), (2, 5)], "b5 of cols 0,1,2"),
        ([(0, 0), (0, 1), (0, 2)], "b0,b1,b2 of col 0"),
    ]:
        pat = np.zeros(A, dtype=np.int64)
        for bi, (col, bit) in enumerate(bits_spec):
            pat |= (((aw[:, col] >> bit) & 1) << bi)
        # Count global excess over ideal 184 per pattern (for 1472 rows):
        cnt_glob = np.bincount(pat, minlength=8)
        # Also per group max deviation from len/8
        max_dev = 0
        tot_excess = 0
        for lo, hi in groups:
            cg = np.bincount(pat[lo:hi], minlength=8)
            need = (hi - lo) / 8.0
            tot_excess += int(np.sum(np.maximum(0, cg - int(np.ceil(need)))))
            max_dev = max(max_dev, int(cg.max() - cg.min()))
        print(f"  3-bit pattern [{desc}]: global={cnt_glob.tolist()}, per-group excess={tot_excess}, max_spread={max_dev}")

    # Check 1-bit and 2-bit patterns!
    for bits_spec, desc in [
        ([(0, 0)], "b0 of col 0"),
        ([(0, 0), (1, 0)], "b0 of cols 0,1"),
        ([(3, 0), (4, 0)], "b0 of cols 3,4"),
        ([(4, 0), (5, 0)], "b0 of cols 4,5"),
    ]:
        k = len(bits_spec)
        pat = np.zeros(A, dtype=np.int64)
        for bi, (col, bit) in enumerate(bits_spec):
            pat |= (((aw[:, col] >> bit) & 1) << bi)
        cnt_glob = np.bincount(pat, minlength=1 << k)
        tot_exc = 0
        for lo, hi in groups:
            cg = np.bincount(pat[lo:hi], minlength=1 << k)
            # In a full bank of 8, each k-bit pattern needs 8/(2^k) rows!
            # Check how many rows in group are dead on at least one of the cols
            tot_exc += int(np.sum(np.maximum(0, cg - int(np.ceil((hi - lo) / (1 << k))))))
        print(f"  {k}-bit pattern [{desc}]: global={cnt_glob.tolist()}, per-group excess={tot_exc}")
