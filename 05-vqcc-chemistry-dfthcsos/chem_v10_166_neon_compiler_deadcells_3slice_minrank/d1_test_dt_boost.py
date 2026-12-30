# SPDX-License-Identifier: Apache-2.0
"""Deliverable 1 Exact Feasibility Probe: Measure bank-by-bank dead-cell subspace dim(D_h)
and exact rank/dt reduction achievable on #148 (and #161) at 0.000000 mHa chemistry loss!
"""
from __future__ import annotations

import numpy as np

import guard166 as g

g.setup_apache_paths()
import compile_table as d
from d1_deadcells_probe import compute_givens_deadmask
from gl_general_153 import contract_general, pack_bits_35, unpack_bits_35
from priority66_153 import G555, P66, Q66
from v10_hybrid_compile_v159 import inspect_batch_v159, load_candidate_input


def gf2_rank_rows(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    A = M.copy().astype(np.uint8)
    r, c = A.shape
    rk = 0
    for col in range(c):
        piv = -1
        for i in range(rk, r):
            if A[i, col]:
                piv = i
                break
        if piv < 0:
            continue
        if piv != rk:
            A[[rk, piv]] = A[[piv, rk]]
        mask = A[:, col].astype(bool)
        mask[rk] = False
        if np.any(mask):
            A[mask] ^= A[rk]
        rk += 1
        if rk == r:
            break
    return rk


def gf2_nullspace_rows(M: np.ndarray) -> np.ndarray:
    """Return basis of {v : M @ v == 0} over GF(2), shape (nullity, ncols)."""
    return d._gf2_nullspace(M.astype(np.uint8))


def legal_lane_bit_toggles(delta: np.ndarray, low_bits: int) -> tuple[list[list[int]], np.ndarray, list[int]]:
    """Find per-lane legal bit toggle masks (7-bit uint8) that:
      1) preserve car5 parity (`b5 ^ b6` unchanged => b5 and b6 flip together, i.e., toggle 0x60)
      2) preserve the exact mixed output subspace `span(fan)` of `delta` (do NOT increase m!)
    Returns (lane_toggles, fan_basis_35_x_m, fan_masks).
    """
    X, fan, _, _, _ = contract_general(delta, low_bits=low_bits)
    m = len(fan)
    # Build 35 x m matrix of fan columns? Wait: fan[i] is a 35-bit mask saying which output bits
    # receive column i of X! Wait: let's check what contract_general outputs!
    # In contract_general: delta_bits[a, b] = pure_hi[h, b] ^ pure_lo[l, b] ^ XOR_i X[h, mask, i]*((fan[i]>>b)&1)
    # Wait: a bit toggle vector t in GF(2)^35 stays inside the mixed output space iff t is in span(col_space of M_mix),
    # i.e. t is a linear combination of the rows of fan? NO: let's verify!
    # For fixed (h, l), the 35-bit mixed vector is XOR_{i=0}^{m-1} X[h, l, i] * fan[i]?!
    # Let's check directly by testing fan basis!
    F_rows = np.array([[(fm >> b) & 1 for b in range(35)] for fm in fan], dtype=np.uint8)  # (m, 35)
    # Any 35-bit toggle vector t in rowspace(F_rows) stays inside span(fan)!
    #Wait: also we can add any vector that ONLY affects pure_hi/pure_lo? No, a single-cell toggle at (h,l)
    # affects mixed part iff it's nonzero in the mixed coordinates. So t MUST lie in rowspace(F_rows)!
    # AND t must preserve car5 parity: for each lane ln, t[7*ln+5] == t[7*ln+6].
    # AND t must be supported on a SINGLE lane ln (since only dead cells in lane ln can be toggled independently)!
    # So for each lane ln, find basis of {v in GF(2)^7 : v[5]==v[6] and embed(v, ln) in rowspace(F_rows)}.
    lane_toggles: list[list[int]] = []
    # Precompute nullspace of F_rows: {u in GF(2)^35 : F_rows @ u == 0}
    F_null = gf2_nullspace_rows(F_rows)  # (35-m, 35)
    for ln in range(5):
        # 6 candidate generators in lane ln: b0, b1, b2, b3, b4, (b5^b6)
        gens = [1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, (1 << 5) | (1 << 6)]
        # Matrix of constraints on 6 coeffs: F_null[:, 7*ln:7*ln+7] @ G_mat == 0
        G_mat = np.array([[(g_m >> b) & 1 for b in range(7)] for g_m in gens], dtype=np.uint8).T  # (7, 6)
        C = (F_null[:, 7 * ln : 7 * ln + 7] @ G_mat) & 1  # (35-m, 6)
        ker = gf2_nullspace_rows(C)  # (k_ln, 6)
        togs = []
        for row in ker:
            mask7 = 0
            for gi, bit in enumerate(row):
                if bit:
                    mask7 ^= gens[gi]
            if mask7:
                togs.append(mask7)
        lane_toggles.append(togs)
    return lane_toggles, F_rows, fan


def test_batch_dead_freedom(w: np.ndarray, dead: np.ndarray, k: int, prev_dense: bool, next_dense: bool):
    A = w.shape[0]
    prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
    nxt = w[:, 5 * k : 5 * (k + 1)]
    delta = (prev ^ nxt).astype(np.uint8)
    info = inspect_batch_v159(prev, nxt)
    low_bits = 3 if (info["m"] == 30 and info["L"] == 15) else 4
    M_sz = 1 << low_bits
    H_main = A // M_sz  # 184 for 3|8, 92 for 4|7 (since A=1473 -> rem=1, T_post drops last bank!)

    d_curr = dead[:, 5 * k : 5 * (k + 1)]
    d_prev = np.zeros_like(d_curr) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
    free_mask = np.zeros_like(d_curr)
    if next_dense:
        free_mask |= d_curr
    if prev_dense:
        free_mask |= d_prev

    lane_togs, F_rows, fan = legal_lane_bit_toggles(delta[: H_main * M_sz], low_bits=low_bits)
    X_m, fan_m, _, _, act_m = contract_general(delta[: H_main * M_sz], low_bits=low_bits)
    m = len(fan_m)
    L = len(act_m)

    # Verify each lane toggle maps cleanly to coordinates in 0..m-1!
    # Solve F_rows.T @ coeff == embed(tog, ln)
    F_piv = {}
    for ci, fm in enumerate(fan_m):
        d._add(F_piv, fm, 1 << ci)
    lane_coords: list[list[int]] = []
    for ln in range(5):
        coords = []
        for tog in lane_togs[ln]:
            emb = tog << (7 * ln)
            sol = d._solve(F_piv, emb)
            assert sol is not None, f"Toggle {tog} in lane {ln} not in fan span!"
            coords.append(sol)
        lane_coords.append(coords)

    # Precompute ANF toggle vector of length (M_sz - 1) for flipping low address l in 0..M_sz-1
    # Note: for a 1-bank vector f of length M_sz with f[l]=1 (else 0), mixed part is f ^ f[0],
    # and ANF[mask] = XOR_{s subset mask} (f[s] ^ f[0]) for mask = 1..M_sz-1.
    anf_of_l = np.zeros((M_sz, M_sz - 1), dtype=np.uint8)
    for l in range(M_sz):
        vec = np.zeros(M_sz, dtype=np.uint8)
        vec[l] = 1
        vec ^= vec[0]
        # Mobius transform for ANF
        anf = vec.copy()
        for bit in range(low_bits):
            for idx in range(M_sz):
                if idx & (1 << bit):
                    anf[idx] ^= anf[idx ^ (1 << bit)]
        anf_of_l[l] = anf[1:]

    # Restrict to active masks (for L=12, keep only combinations in bank h with zero ANF on omitted masks!)
    omitted = [mk - 1 for mk in range(1, M_sz) if mk not in act_m]  # 0-indexed into M_sz-1

    # Count free degrees of freedom per bank h = 1..H_main-1 (bank 0 is reference; could edit bank 0 too,
    # which shifts ALL banks simultaneously!)
    bank_dims = []
    for h in range(1, H_main):
        d_h = 0
        for ln in range(5):
            n_t = len(lane_coords[ln])
            if n_t == 0:
                continue
            ls = np.flatnonzero(free_mask[h * M_sz : (h + 1) * M_sz, ln])
            if len(ls) == 0:
                continue
            if omitted:
                # Filter ls combinations that have 0 on omitted ANF indices
                sub = anf_of_l[ls][:, omitted].T  # (len(omitted), len(ls))
                ker = gf2_nullspace_rows(sub)
                d_h += len(ker) * n_t
            else:
                d_h += len(ls) * n_t
        bank_dims.append(d_h)

    bank_dims = np.array(bank_dims)
    print(
        f"  B{k:2d} ({'3|8' if low_bits==3 else '4|7'}, m={m:2d}, L={L:2d}) lane_togs={[len(x) for x in lane_togs]} "
        f"H-1={H_main-1:3d} banks_zero={int((bank_dims==0).sum()):3d} "
        f"banks_lt4={int((bank_dims<4).sum()):3d} banks_lt8={int((bank_dims<8).sum()):3d} "
        f"min/med/mean/max_dh={bank_dims.min()}/{int(np.median(bank_dims))}/{bank_dims.mean():.1f}/{bank_dims.max()}",
        flush=True,
    )

    # Now compute the EXACT projected-out matrix: for EACH bank h=1..H_main-1,
    # compute the orthogonal complement of D_h inside the block space!
    # Wait: test on a single block first:
    # - For 3|8 (L=7, m=30): full block is 7*30 = 210 cols!
    # - For 4|7 L=15 m=20: test G555 blocks P, Q, R (each 5*20 = 100 cols) AND FULL 15*20 = 300 cols!
    # - For 4|7 L=12 m=16: test P66, Q66 (each 6*16 = 96 cols)!
    def check_block_quotient_nullity(col_masks: list[int], label: str):
        # col_masks are 1-based ANF mask indices (e.g. [1..7] or P=[1,2,3,7,11])
        Ls = len(col_masks)
        N_col = Ls * m
        # Exact row vector of X_m[h, col_masks, :] has length N_col = Ls * m.
        # For each bank h, D_h has dim d_h in GF(2)^{N_col}.
        # Wait: A single parity check c in GF(2)^{N_col} is achievable on bank h iff
        # either c not in D_h^\perp OR row_h . c == 0!
        # More simply, to find a GUARANTEED simultaneously-achievable subspace K' of dimension dt:
        # Take the rows of X_m[h] ONLY for banks where dim(D_h|_block) < threshold!
        # Wait: even better! Project row_h into D_h^\perp? No, D_h varies by bank h, so if we just
        # count how many banks have dim(D_h|_block) == 0, those banks are HARD constraints on K'!
        # Even tighter: on a bank with d_h = 0, we have 1 hard constraint row_h . c = 0.
        # On a bank with d_h >= dt, ANY dt checks are ALWAYS achievable (with high prob, when rank(D_h @ K'^T) == dt)!
        blk_idx = [mk - 1 for mk in col_masks]
        dh_blk = []
        hard_rows = []
        for h in range(1, H_main):
            vecs = []
            for ln in range(5):
                if not lane_coords[ln]:
                    continue
                ls = np.flatnonzero(free_mask[h * M_sz : (h + 1) * M_sz, ln])
                if len(ls) == 0:
                    continue
                if omitted:
                    sub = anf_of_l[ls][:, omitted].T
                    ker = gf2_nullspace_rows(sub)
                    anf_vecs = (ker @ anf_of_l[ls]) & 1  # (n_ker, M_sz-1)
                else:
                    anf_vecs = anf_of_l[ls]
                anf_sub = anf_vecs[:, blk_idx]  # (n_v, Ls)
                for av in anf_sub:
                    if not np.any(av):
                        continue
                    for c_mask in lane_coords[ln]:
                        v = np.zeros((Ls, m), dtype=np.uint8)
                        for ci in range(m):
                            if (c_mask >> ci) & 1:
                                v[:, ci] = av
                        vecs.append(v.ravel())
            rk_h = gf2_rank_rows(np.array(vecs, dtype=np.uint8)) if vecs else 0
            dh_blk.append(rk_h)
            if rk_h == 0:
                hard_rows.append(X_m[h, col_masks, :].ravel())
        dh_blk = np.array(dh_blk)
        orig_rk = gf2_rank_rows(X_m[1:, col_masks, :].reshape(H_main - 1, N_col))
        hard_rk = gf2_rank_rows(np.array(hard_rows, dtype=np.uint8)) if hard_rows else 0
        print(
            f"      [{label:6s}] N_col={N_col:3d} orig_rk={orig_rk:3d} (d_phi={N_col-orig_rk:2d}) | "
            f"blk_dh: zero={int((dh_blk==0).sum()):3d} lt4={int((dh_blk<4).sum()):3d} "
            f"med={int(np.median(dh_blk)):2d} max={dh_blk.max():2d} | hard_rk={hard_rk:3d}",
            flush=True,
        )

    if low_bits == 3 and m == 30 and free_mask.any():
        check_block_quotient_nullity(list(range(1, 8)), "3|8_L7")
    elif low_bits == 4 and L == 15 and free_mask.any():
        for lbl, gs in zip(("P5", "Q5", "R5"), G555):
            check_block_quotient_nullity(gs, lbl)
    elif low_bits == 4 and L == 12 and free_mask.any():
        check_block_quotient_nullity(P66, "P66")
        check_block_quotient_nullity(Q66, "Q66")


def main():
    for name, path in [("#148", g.INP_148_ZIP), ("#161", g.INP_161_ZIP)]:
        w, arrs, _ = load_candidate_input(path)
        tree = np.asarray(arrs["tree_edges"], dtype=np.int64)
        dead = compute_givens_deadmask(w, tree)
        A = w.shape[0]
        infos = [
            inspect_batch_v159(
                np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k],
                w[:, 5 * k : 5 * (k + 1)],
            )
            for k in range(15)
        ]
        print(f"\n================ {name} DEAD-CELL BLOCK FREEDOM ================", flush=True)
        for k in range(15):
            next_dense = (k == 14) or (infos[k + 1]["m"] == 30 and infos[k + 1]["L"] == 15)
            prev_dense = (k > 0) and (infos[k - 1]["m"] == 30 and infos[k - 1]["L"] == 15)
            test_batch_dead_freedom(w, dead, k, prev_dense, next_dense)
    print(f"\nDONE peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
