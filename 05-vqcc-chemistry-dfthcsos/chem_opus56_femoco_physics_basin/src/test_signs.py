# SPDX-License-Identifier: Apache-2.0
"""canonical_signs of the training script: rows unchanged up to a sign, top two bits equal in every word."""
import guard
import femoco as f

import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
rng = np.random.default_rng(0)
z = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
t = f.load_table(f.TABLES["cold43"])
edges = np.array(tr.DEFAULT_TREE)
quarter = rng.choice([0, 32, 64, 96, 5, 90], (400, 75))  # many exact quarter turns
for name, words, e, b in (("random 7-bit", rng.integers(0, 128, (400, 75)), edges, 7), ("random 6-bit", rng.integers(0, 64, (400, 75)), edges, 6),
                          ("random 8-bit", rng.integers(0, 256, (400, 75)), edges, 8), ("quarter turns", quarter, edges, 7),
                          ("cold43", t["words"], t["edges"], 7), ("r15", z["angle_words"], z["tree_edges"], 7)):
    new = tr.canonical_signs(np.asarray(words), np.asarray(e), b)
    u, v = (tr.dm.reconstruct_u_vectors(np.asarray(q) / 2 ** (b - 1), np.asarray(e)) for q in (words, new))
    sign = np.sign(np.einsum("ij,ij->i", u, v))
    print(f"{name:14s} largest row change {abs(v * sign[:, None] - u).max():.1e}  top two bits equal {np.mean((new >> (b - 1)) == ((new >> (b - 2)) & 1)):.6f}  range ok {new.min() >= 0 and new.max() < 2 ** b}")
