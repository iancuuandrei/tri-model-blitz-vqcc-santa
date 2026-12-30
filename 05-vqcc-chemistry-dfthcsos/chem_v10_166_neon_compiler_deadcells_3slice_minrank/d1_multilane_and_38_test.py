# SPDX-License-Identifier: Apache-2.0
"""Check (1) multi-lane simultaneous dead-cell toggles on #148/#161 followers,
and (2) exact dead-cell K_hard dt-boost potential on #148 B0, B1, B2, B3 (3|8)!
"""
from __future__ import annotations

import numpy as np

import guard166 as g

g.setup_apache_paths()
import compile_table as d
from d1_deadcells_probe import compute_givens_deadmask
from gl_general_153 import contract_general
from v10_hybrid_compile_v159 import inspect_batch_v159, load_candidate_input


def check_multilane_follower_toggles(name: str, path):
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
    print(f"=== {name} MULTI-LANE DEAD-CELL TOGGLES ON FOLLOWERS ===", flush=True)
    for k in range(15):
        info = infos[k]
        if info["m"] == 30 and info["L"] == 15:
            continue
        next_dense = (k == 14) or (infos[k + 1]["m"] == 30 and infos[k + 1]["L"] == 15)
        prev_dense = (k > 0) and (infos[k - 1]["m"] == 30 and infos[k - 1]["L"] == 15)
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        d_prev = np.zeros_like(d_curr) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
        free = np.zeros_like(d_curr)
        if next_dense:
            free |= d_curr
        if prev_dense:
            free |= d_prev

        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
        nxt = w[:, 5 * k : 5 * (k + 1)]
        delta = (prev ^ nxt).astype(np.uint8)
        X, fan, _, _, act = contract_general(delta, low_bits=4)
        F_rows = np.array([[(fm >> b) & 1 for b in range(35)] for fm in fan], dtype=np.uint8)
        F_null = d._gf2_nullspace(F_rows)  # (35-m, 35)

        # Group addresses by their 5-bit dead-lane pattern (1..31)
        pat = (
            free[:, 0].astype(int)
            | (free[:, 1].astype(int) << 1)
            | (free[:, 2].astype(int) << 2)
            | (free[:, 3].astype(int) << 3)
            | (free[:, 4].astype(int) << 4)
        )
        # For each pattern p, compute dim of legal car5-preserving 35-bit toggles supported on lanes in p
        pat_dims = {}
        total_dof = 0
        addr_with_dof = 0
        for p in range(1, 32):
            cnt = int(np.sum(pat == p))
            if cnt == 0:
                continue
            gens = []
            for ln in range(5):
                if (p >> ln) & 1:
                    for b in range(5):
                        gens.append(1 << (7 * ln + b))
                    gens.append((1 << (7 * ln + 5)) | (1 << (7 * ln + 6)))
            G_mat = np.array([[(gm >> b) & 1 for b in range(35)] for gm in gens], dtype=np.uint8).T
            C = (F_null @ G_mat) & 1
            ker = d._gf2_nullspace(C)
            dim = len(ker)
            if dim > 0:
                pat_dims[p] = (cnt, dim)
                total_dof += cnt * dim
                addr_with_dof += cnt
        print(
            f"  B{k:2d} m={info['m']:2d} L={info['L']:2d}: total_multilane_dof={total_dof:4d} "
            f"on {addr_with_dof:3d} addrs | patterns(mask:(cnt,dim))={pat_dims}",
            flush=True,
        )

    # Also check how many SINGLE-batch dead cells B0, B1, B2 have (so B0 uses ONLY B0, B1 ONLY B1, B2 ONLY B2)
    print(f"=== {name} NON-OVERLAPPING 3|8 DENSE DEAD CELLS (B_k edits ONLY column k) ===", flush=True)
    for k in (0, 1, 2, 3, 6, 9, 11, 13):
        info = infos[k]
        if not (info["m"] == 30 and info["L"] == 15):
            continue
        next_dense = (k == 14) or (infos[k + 1]["m"] == 30 and infos[k + 1]["L"] == 15)
        if not next_dense:
            continue
        d_curr = dead[:1472, 5 * k : 5 * (k + 1)].reshape(184, 8, 5)
        cnt_bank = d_curr.sum(axis=(1, 2))  # dead cells per 8-row bank (each = 6 free bits!)
        # Bank 0 is reference; banks 1..183 are mixed rows
        c1 = cnt_bank[1:]
        print(
            f"  B{k:2d} (own col only, safe for dense B{k+1}): total_cells={int(c1.sum()):3d} "
            f"banks_zero={int((c1==0).sum()):3d} banks_ge1(>=6b)={int((c1>=1).sum()):3d} "
            f"banks_ge2(>=12b)={int((c1>=2).sum()):3d} banks_ge3(>=18b)={int((c1>=3).sum()):3d} "
            f"max_cells={int(c1.max())}",
            flush=True,
        )


def main():
    check_multilane_follower_toggles("#148", g.INP_148_ZIP)
    check_multilane_follower_toggles("#161", g.INP_161_ZIP)
    print(f"DONE peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
