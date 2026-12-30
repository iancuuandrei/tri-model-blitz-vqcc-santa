# SPDX-License-Identifier: Apache-2.0
"""Inspect exact dead-cell structure on #148 (11/127/35) and #161 (11/127/35) for
Deliverable 1 exploitation inside cache89_153 (3|8) and priority66_153 / 4+7 followers!
"""
from __future__ import annotations

import numpy as np

import guard166 as g

g.setup_apache_paths()
from d1_deadcells_probe import compute_givens_deadmask
from gl_general_153 import contract_general, pack_bits_35, unpack_bits_35
from v10_hybrid_compile_v159 import inspect_batch_v159, load_candidate_input


def inspect_dead_exploitation(name: str, path):
    w, arrs, shape = load_candidate_input(path)
    tree = np.asarray(arrs["tree_edges"], dtype=np.int64)
    dead = compute_givens_deadmask(w, tree)
    A = w.shape[0]
    print(f"\n================ {name} (A={A}) ================", flush=True)
    # Classify every batch
    infos = []
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
        nxt = w[:, 5 * k : 5 * (k + 1)]
        infos.append(inspect_batch_v159(prev, nxt))

    # For each batch k, check:
    # 1) Which dead cells in batch k (or k-1) are "isolated" to batch k (i.e. neighbor is dense)
    # 2) Within each 16-row bank h, how many dead cells exist per lane?
    # 3) On follower batches, which bits of each lane are actually active in delta_k?
    for k in range(15):
        info = infos[k]
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
        nxt = w[:, 5 * k : 5 * (k + 1)]
        delta = (prev ^ nxt).astype(np.uint8)
        X, fan, hi, lo, act = contract_general(delta, low_bits=4)
        # Active bit positions in 0..34 that appear in any fan mask
        active_bits_35 = set()
        for fm in fan:
            for b in range(35):
                if (fm >> b) & 1:
                    active_bits_35.add(b)
        lane_active = [sorted(b % 7 for b in active_bits_35 if b // 7 == ln) for ln in range(5)]

        # Free dead cells for batch k without harming any OTHER follower:
        # - dead in word-column k is free if k==14 or infos[k+1] is dense
        # - dead in word-column k-1 is free if k>0 and infos[k-1] is dense
        next_is_dense = (k == 14) or (infos[k + 1]["m"] == 30 and infos[k + 1]["L"] == 15)
        prev_is_dense = (k > 0) and (infos[k - 1]["m"] == 30 and infos[k - 1]["L"] == 15)
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        d_prev = np.zeros_like(d_curr) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
        free_mask = np.zeros_like(d_curr)
        if next_is_dense:
            free_mask |= d_curr
        if prev_is_dense:
            free_mask |= d_prev

        # Count banks with >= 1 dead cell and banks with ALL 16 rows dead in a lane
        H16 = A // 16
        d_blk = free_mask[: H16 * 16].reshape(H16, 16, 5)
        cnt_per_bank = d_blk.sum(axis=1)  # (H16, 5)
        banks_any = int((cnt_per_bank > 0).sum())
        banks_full = int((cnt_per_bank == 16).sum())
        banks_ge4 = int((cnt_per_bank >= 4).sum())
        max_in_bank = int(cnt_per_bank.max())

        # Check L=12 dead-cell compatibility: how many dead cells in a bank span a vector
        # orthogonal to omitted masks {9, 11, 13}?
        l12_dof = 0
        if info["L"] == 12:
            # ANF rows for omitted masks 9, 11, 13 (values of mask m on l=0..15)
            # A toggle vector v in GF(2)^16 has zero ANF at m iff sum_{l subset m} v[l] = 0!
            # Wait: ANF[m] = XOR_{l: (l & m) == l} v[l]
            omitted = [m for m in range(1, 16) if m not in act]
            C_om = np.array([[(l & m) == l for l in range(16)] for m in omitted], dtype=np.uint8)
            for h in range(H16):
                for ln in range(5):
                    ls = np.flatnonzero(d_blk[h, :, ln])
                    if len(ls) > 0:
                        sub = C_om[:, ls]
                        # GF(2) rank of sub
                        rk = 0
                        M = sub.copy()
                        for col in range(M.shape[1]):
                            piv = -1
                            for r in range(rk, M.shape[0]):
                                if M[r, col]:
                                    piv = r
                                    break
                            if piv >= 0:
                                M[[rk, piv]] = M[[piv, rk]]
                                for r in range(M.shape[0]):
                                    if r != rk and M[r, col]:
                                        M[r] ^= M[rk]
                                rk += 1
                        l12_dof += len(ls) - rk

        # Check active bit count (note: b5 and b6 must flip together to keep car5 invariant)
        # In fan, b6 is usually eliminated by car5 -> active bits in 0..5 are ALL independent!
        free_bit_flips = sum(int(free_mask[:, ln].sum()) * len(lane_active[ln]) for ln in range(5))
        print(
            f"  B{k:2d} m={info['m']:2d} L={info['L']:2d} prevD={int(prev_is_dense)} nextD={int(next_is_dense)} "
            f"free_cells={int(free_mask.sum()):4d} free_bit_flips={free_bit_flips:5d} "
            f"banks(any={banks_any:3d},ge4={banks_ge4:3d},full={banks_full:2d},max={max_in_bank:2d}) "
            + (f"L12_dof={l12_dof} " if info["L"] == 12 else "")
            + f"lane_bits={[len(x) for x in lane_active]}",
            flush=True,
        )


def main():
    inspect_dead_exploitation("#148", g.INP_148_ZIP)
    inspect_dead_exploitation("#161", g.INP_161_ZIP)
    print(f"\nDONE peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
