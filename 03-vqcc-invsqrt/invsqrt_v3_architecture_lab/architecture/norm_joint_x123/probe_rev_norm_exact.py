# SPDX-License-Identifier: Apache-2.0
"""Exact Attack 3 Probe: For skip's 34-swap U7 reverse shift, find ALL valid zero-T
degree-2 erasure pairs (a_c, b_c) for P2 (c=1), P3 (c=2), P4 (c=3), P5 (c=4), P6 (c=5),
P7 (c=6), P8 (c=7), P9 (c=8)!!

Check TWO things:
  1. For each lane and each c in 1..8, compute the EXACT subspace of vectors v in
     span(17 switch diffs + 11 linear X) ∩ V_deg2(Q_avail(c)) with row[c] == e_{10-c} and row[k>c] == 0.
     Print its dimension and ALL minimal support patterns nz_k(< c)!!
  2. Check if there is a disjoint pair (a_c, b_c) with nz_k(a_c) ∩ nz_k(b_c) == empty
     (so (a_c ^ P_c) * (b_c ^ P_c) == P_{c+1} for 0.00 T!!), OR even allowing a_c[k]*b_c[k]
     to be cancelled by a single linear/quadratic Q*x term!
  3. ALSO check the SAME on butterfly/alternative 17-swap networks (including U5 and U6!)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_rev_norm_span import ROUTES, simulate_switch_diffs, gf2_rref, gf2_solve

def gf2_nullspace(M):
    M, pivs = gf2_rref(M)
    n = M.shape[1]
    piv_cols = {c for _, c in pivs}
    free_cols = [c for c in range(n) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        v = np.zeros(n, dtype=np.uint8)
        v[fc] = 1
        for r, pc in pivs:
            v[pc] = M[r, fc]
        basis.append(v)
    return np.array(basis, dtype=np.uint8) if basis else np.zeros((0, n), dtype=np.uint8)

def analyze_routes(routes, label="SKIP_U7", with_p3=False):
    print(f"\n==================== {label} (with_p3={with_p3}) ====================")
    diffs = simulate_switch_diffs(routes)
    live_pairs = [(k, j) for k in range(10) for j in range(11 - k)]
    N_live = len(live_pairs)

    P_vec = {i: np.array([int(k >= i) for k in range(10)], dtype=np.uint8) for i in range(1, 10)}
    Q_vec = {
        '0': np.ones(10, dtype=np.uint8),
        '1': P_vec[1],
        '2': P_vec[2],
        '3': P_vec[3],
        '4': P_vec[4],
        '5': P_vec[5] ^ P_vec[3],
        '6': P_vec[6],
        '7': P_vec[7] ^ P_vec[3],
        '8': P_vec[8],
        '9': P_vec[9] ^ P_vec[3],
    }
    if with_p3:
        avail_map = {c: [str(i) for i in range(c + 1)] for c in range(1, 9)}
    else:
        avail_map = {
            1: ['0', '1'],
            2: ['0', '1', '2'],
            3: ['0', '1', '2'],
            4: ['0', '1', '2', '4'],
            5: ['0', '1', '2', '4', '5'],
            6: ['0', '1', '2', '4', '5', '6'],
            7: ['0', '1', '2', '4', '5', '6', '7'],
            8: ['0', '1', '2', '4', '5', '6', '7', '8'],
        }

    # Build lane matrices B[lane]
    Bs = []
    Bnames = []
    for lane in (0, 1):
        cols, names = [], []
        for i in range(len(routes[lane])):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, j) in enumerate(live_pairs):
                v[idx] = diffs[lane][i][k, j]
            cols.append(v); names.append(f"sw{i}")
        for j in range(11):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, jj) in enumerate(live_pairs):
                if jj == j: v[idx] = 1
            cols.append(v); names.append(f"x{2*j+lane}")
        Bs.append(np.column_stack(cols))
        Bnames.append(names)

    for c_cls in range(1, 9):
        q_keys = avail_map[c_cls]
        D_cols = []
        D_names = []
        for qk in q_keys:
            qv = Q_vec[qk]
            for j in range(11):
                v = np.zeros(N_live, dtype=np.uint8)
                for idx, (k, jj) in enumerate(live_pairs):
                    if jj == j: v[idx] = qv[k]
                D_cols.append(v); D_names.append(f"{qk}*x{j}")
        D = np.column_stack(D_cols)
        nD = D.shape[1]

        # For each lane, find ALL achievable zero-mask patterns S_zero subset of {0..c_cls-1}!
        # Even better: check EVERY subset S_zero (or find the affine space of solutions first, then check which masks of k<c can be zeroed!)
        lane_masks = [{}, {}]
        for lane in (0, 1):
            B = Bs[lane]; nB = B.shape[1]
            # Base linear system: B@alpha + D@beta == 0, row[c]==e_{10-c}, row[k>c]==0
            c23_r, c23_b = [], []
            for idx, (k, j) in enumerate(live_pairs):
                if k == c_cls:
                    r = np.zeros(nB + nD, dtype=np.uint8); r[:nB] = B[idx]
                    c23_r.append(r); c23_b.append(int(j == 10 - c_cls))
                elif k > c_cls:
                    r = np.zeros(nB + nD, dtype=np.uint8); r[:nB] = B[idx]
                    c23_r.append(r); c23_b.append(0)
            A0 = np.vstack([np.hstack([B, D]), np.array(c23_r, dtype=np.uint8)])
            b0 = np.concatenate([np.zeros(N_live, dtype=np.uint8), np.array(c23_b, dtype=np.uint8)])
            p0 = gf2_solve(A0, b0)
            if p0 is None:
                continue
            ns = gf2_nullspace(A0)
            # Project p0 and ns onto the live_pairs with k < c_cls!
            k_idxs = {k: [idx for idx, (kk, jj) in enumerate(live_pairs) if kk == k] for k in range(c_cls)}
            # Compute all achievable zero-subsets S subset of {0..c_cls-1} via DFS on k=0..c_cls-1!
            # Actually, simply test which subsets S of {0..c_cls-1} can be simultaneously forced to 0!
            # Wait: 2^c_cls <= 256, and testing via solving a tiny matrix of size <= (c_cls*11, len(ns)) is instant!
            # Project B onto k < c_cls for p0 and ns:
            vp0 = (B @ p0[:nB]) & 1
            vns = (B @ ns[:, :nB].T) & 1 if len(ns) > 0 else np.zeros((N_live, 0), dtype=np.uint8)
            # Deduplicate columns of vns (only distinct effects on v matter!)
            if vns.shape[1] > 0:
                _, pivs_v = gf2_rref(vns.T)
                keep = [r for r, _ in pivs_v]
                # Actually just use RREF of vns on rows k < c_cls!
            for mask in range(1 << c_cls):
                # Enforce v[k, :] == 0 for every k with (mask >> k) & 1 == 1!
                rows_m = []
                for k in range(c_cls):
                    if (mask >> k) & 1:
                        rows_m.extend(k_idxs[k])
                if not rows_m:
                    sol_m = np.zeros(vns.shape[1], dtype=np.uint8)
                else:
                    sol_m = gf2_solve(vns[rows_m], vp0[rows_m])
                if sol_m is not None:
                    # Record exact nonzero mask of v = vp0 ^ vns @ sol_m
                    v_tot = (vp0 ^ ((vns @ sol_m) & 1)) if vns.shape[1] > 0 else vp0
                    nz_mask = 0
                    for k in range(c_cls):
                        if np.any(v_tot[k_idxs[k]]):
                            nz_mask |= (1 << k)
                    if nz_mask not in lane_masks[lane]:
                        # Reconstruct full alpha, beta
                        full = p0.copy()
                        if len(ns) > 0:
                            full ^= (sol_m @ ns) & 1
                        lane_masks[lane][nz_mask] = (full[:nB], full[nB:])

        # Check if there exists (m0 in lane0, m1 in lane1) with (m0 & m1) == 0!!
        disjoint = []
        for m0 in lane_masks[0]:
            for m1 in lane_masks[1]:
                if (m0 & m1) == 0:
                    disjoint.append((bin(m0).count('1') + bin(m1).count('1'), m0, m1))
        disjoint.sort()
        min_a = min((bin(m).count('1') for m in lane_masks[0]), default=99)
        min_b = min((bin(m).count('1') for m in lane_masks[1]), default=99)
        if disjoint:
            _, m0, m1 = disjoint[0]
            a_al, a_be = lane_masks[0][m0]
            b_al, b_be = lane_masks[1][m1]
            a_sw = [Bnames[0][i] for i in range(len(a_al)) if a_al[i]]
            b_sw = [Bnames[1][i] for i in range(len(b_al)) if b_al[i]]
            print(f"  *** c={c_cls} (erase P{c_cls+1}): DISJOINT PAIR FOUND!! m0={m0:0{c_cls}b}, m1={m1:0{c_cls}b} ***")
            print(f"        a_{c_cls} ({len(a_sw)}): {a_sw}")
            print(f"        b_{c_cls} ({len(b_sw)}): {b_sw}")
        else:
            # Find closest overlap!
            best_ov = min(((bin(m0 & m1).count('1'), m0, m1) for m0 in lane_masks[0] for m1 in lane_masks[1]), default=(99,0,0))
            print(f"  c={c_cls} (erase P{c_cls+1}): NO disjoint pair (min_nz a={min_a}, b={min_b}, min_overlap={best_ov[0]} at {best_ov[1]:0{c_cls}b} & {best_ov[2]:0{c_cls}b})")

if __name__ == "__main__":
    analyze_routes(ROUTES, "SKIP_U7", with_p3=False)
    analyze_routes(ROUTES, "SKIP_U7", with_p3=True)
