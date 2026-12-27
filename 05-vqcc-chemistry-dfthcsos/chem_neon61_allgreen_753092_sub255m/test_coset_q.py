# SPDX-License-Identifier: Apache-2.0
"""Quick 5-second test of coset-structured Q (Phi_{y1} + Phi_{y2} + ...) and exact pool size
diagnostics at d=18, 20, 22 on Target A J=5 M=8 with Theorem 9 flex banks (free_bits >= 24)!
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
sys.path.insert(0, str(WS))
from phase1_optimize_dead_packing import exact_deadmask, optimize_commuting_topo, optimize_row_perm_targetA, gf2_nullspace


def main():
    z = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    dead = exact_deadmask(aw, edges)
    topo = optimize_commuting_topo(edges, dead, J=5)
    perm, _, _ = optimize_row_perm_targetA(dead[:, topo], R=11, B=127, J=5)
    aw_p = aw[perm][:, topo]
    dead_p = dead[perm][:, topo]

    # Check d_phi when flex threshold is >= 24 free bits (>= 4 dead cells per bank) across all 15 batches!
    for k in range(15):
        d_blk = dead_p[:1472, 5*k:5*(k+1)].reshape(184, 8, 5)
        f24 = sum(1 for h in range(1, 184) if int(d_blk[h].sum()) * 6 >= 24)
        f18 = sum(1 for h in range(1, 184) if int(d_blk[h].sum()) * 6 >= 18)
        f30 = sum(1 for h in range(1, 184) if int(d_blk[h].sum()) * 6 >= 30)
        print(f"Batch {k:2d}: flex(>=30)={f30:2d} (d_phi={27+f30:2d}) | flex(>=24)={f24:2d} (d_phi={27+f24:2d}) | flex(>=18)={f18:2d} (d_phi={27+f18:2d})")


if __name__ == "__main__":
    main()
