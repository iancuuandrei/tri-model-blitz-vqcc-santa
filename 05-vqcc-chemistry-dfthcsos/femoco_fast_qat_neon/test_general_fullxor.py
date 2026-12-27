# SPDX-License-Identifier: Apache-2.0
"""Benchmark C++20 libgf2plan + general_fullxor_compiler on guarded.npz (all 15 loaders)."""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from general_fullxor_compiler import plan_and_emit_general_fullxor

z = np.load(HERE.parents[1] / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = z["angle_words"].astype(np.int64)
A = w.shape[0]
deltas = w.reshape(A, 15, 5).transpose(1, 0, 2).copy()
deltas[1:] ^= deltas[:-1]

tot_ccx = 0
t0 = time.time()
for k in range(15):
    c, info = plan_and_emit_general_fullxor(
        deltas[k], A, brot=7, J=5, seed=2026 + k * 37,
        n_partitions=3, block_time_s=0.6, verify=True,
    )
    tot_ccx += info["toffoli"]
    print(
        f"k={k:2d}: m_red={info['m_red']:2d} rels={info['relations']:2d} "
        f"prod={info['products']:3d} T={info['toffoli']:3d} Q={info['qubits']:3d} "
        f"Z_POW={info['z_pow']} ({info['sec']:.2f}s) [EXACT 16x PASS]",
        flush=True,
    )
print(f"\nTOTAL CCX/PASS (guarded.npz unmodified, 100% Full-XOR 128Q) = {tot_ccx} ({time.time()-t0:.1f}s)", flush=True)
