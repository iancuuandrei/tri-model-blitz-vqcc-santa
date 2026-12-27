# SPDX-License-Identifier: Apache-2.0
"""One-body error on one table: tree, bits, locking share, then rounds of offset absorption.

Usage: onebody_absorb.py <submission.npz> <tree: default|starter|own> <brot> <share> <rounds>
"""
import guard
import femoco as f
import trees

import importlib.util
import json
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
path, tree, brot, share, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
z = np.load(path)
ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
W = np.asarray(z["H2_I"], float) - w.sum(1)
y = tr.factors(u, w)
edges = {"default": np.array(tr.DEFAULT_TREE), "starter": trees.starter(), "own": z["tree_edges"]}[tree]
store = guard.WORK / f"one-{tree}-b{brot}.npz"
h = ham["base"] - tr.unpack(W.ravel() @ y)
t0 = time.time()
one = tr.OneBody(h, edges, brot)
if store.exists():
    one.words = np.load(store)["words"]
else:
    one.run(share)
    np.savez(store, words=one.words)
_, _, val, h = tr.one_body_error(ham, y, W, one.rows())
one.ev, one.h = torch.as_tensor(val), torch.as_tensor(tr.pack(h))
one.e1 = one.polish()
trail = [1e3 * one.e1]
print(f"tree {tree} brot {brot} share {share}: e1 {1e3 * one.e1:.3f} mHa  [{time.time() - t0:.0f}s]", flush=True)
for k in range(rounds):
    t0 = time.time()
    rows = one.rows()
    moved, W = tr.absorb(ham, y, W, rows)
    _, _, val, h = tr.one_body_error(ham, y, W, rows)
    one.ev, one.h = torch.as_tensor(val), torch.as_tensor(tr.pack(h))
    one.e1 = one.polish(seed=k)
    w2, W2, _ = tr.fix_gap(ham, h, w, W)
    m, _, _ = tr.table_metrics(ham, u, w2, W2, one.rows())
    trail.append(1e3 * m["error_1"])
    print(f"round {k}: offsets {1e3 * moved:.3f}, words {1e3 * one.e1:.3f} | e1 {1e3 * m['error_1']:.3f} e2 {1e3 * m['error_2']:.3f} lambda_eff {m['lambda_eff']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
with open(guard.WORK / "onebody_absorb.jsonl", "a") as o:
    o.write(json.dumps(dict(path=path, tree=tree, brot=brot, share=share, trail=trail)) + "\n")
