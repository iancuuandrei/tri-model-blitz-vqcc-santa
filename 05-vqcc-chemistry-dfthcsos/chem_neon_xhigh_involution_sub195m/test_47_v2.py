# SPDX-License-Identifier: Apache-2.0
import numpy as np
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import compile_47_batch

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm = compute_dead_mask(aw, edges)

for kb, prev_ok in [(8, True), (3, False), (2, True)]:
    _, st = compile_47_batch(aw.copy(), kb, dm, allow_prev_dead=prev_ok, n_seeds=2, seed_base=42)
    print(f"==> TEST B{kb}: CCX={st['ccx']}, nq={st['nq']}, hint={st['hint']}", flush=True)
