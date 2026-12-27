# SPDX-License-Identifier: Apache-2.0
"""Quick benchmark of upgraded libgf2plan.dll across block shapes [3,3,3,3,3], [4,4,4,3], [5,5,5] on k=0,2,3!"""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import general_fullxor_compiler as gfc

z = np.load(HERE.parents[1] / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = z["angle_words"].astype(np.int64)
A = w.shape[0]
deltas = w.reshape(A, 15, 5).transpose(1, 0, 2).copy()
deltas[1:] ^= deltas[:-1]

for k in [0, 2, 3, 14]:
    _, info = gfc.plan_and_emit_general_fullxor(
        deltas[k], A, brot=7, J=5, seed=2026 + k * 37,
        n_partitions=3, block_time_s=1.2, verify=True,
    )
    print(
        f"UPGRADED k={k:2d}: m_red={info['m_red']:2d} rels={info['relations']:2d} "
        f"prod={info['products']:3d} T={info['toffoli']:3d} Q={info['qubits']:3d} ({info['sec']:.1f}s) [PASS]",
        flush=True,
    )
