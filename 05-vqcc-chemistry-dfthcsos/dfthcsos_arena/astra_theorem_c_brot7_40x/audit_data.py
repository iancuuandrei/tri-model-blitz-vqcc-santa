# SPDX-License-Identifier: Apache-2.0
"""Inspect source tensors used in the experiments."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
CACHE = HERE.parent / "island_neon_real_femoco"
SAMPLE = BASE / "data/official/sample_submission/dfthcsos/submission.npz"
VERIFIER = BASE / "data/official/verifiers/dfthcsos/verify.py"

if __name__ == "__main__":
    for path in [CACHE / "femoco_ref_cache.npz", CACHE / "femoco_h2s_eigs.npz",
                 BASE / "moonshot_dfthcsos/femoco_cache.npz", BASE / "moonshot_dfthcsos/femoco_eigh.npz",
                 SAMPLE]:
        print(path)
        with np.load(path, allow_pickle=False) as data:
            for k, a in data.items():
                print(k, a.shape, a.dtype, a.ravel()[:2])
            if "tree_edges" in data:
                print(data["tree_edges"].T)
