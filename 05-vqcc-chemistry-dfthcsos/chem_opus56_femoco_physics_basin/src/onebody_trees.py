# SPDX-License-Identifier: Apache-2.0
"""Measured 7-bit one-body error of near-equal two-body trees on several h1' targets.

Usage: onebody_trees.py <target,target,...> <tree,tree,...> [share]
Targets: exact (base + M dens), r15 (table in runs/r15-cpu), or a locked table name in work/ (without .npz).
"""
import guard
import trees

import importlib.util
import json
import sys
import time

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def target(name):
    path = guard.WORK / f"h1-{name}.npy"
    if path.exists():
        return np.load(path)
    ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
    if name == "exact":
        h = ham["base"] + tr.unpack(ham["M"] @ ham["dens"])
    elif name == "r15":
        z = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
        w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
        h = ham["base"] - tr.unpack((np.asarray(z["H2_I"], float) - w.sum(1)).ravel() @ tr.factors(u, w))
    else:
        z = np.load(guard.WORK / f"{name}.npz")
        w = np.asarray(z["w"], float)
        k = tr.Kernel(torch.device("cpu"), z["edges"])
        u = k.rows(torch.as_tensor(np.asarray(z["words"]) * 2 * np.pi / 2 ** int(z["brot"])), False)[0].numpy().reshape(w.shape[0], w.shape[1], 76)
        y = tr.factors(u, w)
        W, _ = tr.offsets(ham, y, w.shape, ham["dens"])
        h = ham["base"] - tr.unpack(W.ravel() @ y)
    np.save(path, h)
    return h


share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
for name in sys.argv[1].split(","):
    h = target(name)
    for tree in sys.argv[2].split(","):
        t0 = time.time()
        one = tr.OneBody(h, trees.starter() if tree == "starter" else np.load(guard.WORK / f"tree-{tree}.npy"), 7)
        a = 1e3 * one.run(share)
        b = 1e3 * one.polish()
        row = dict(target=name, tree=tree, share=share, locked=a, polished=b, seconds=time.time() - t0)
        print(f"{name[:12]:12s} {tree:16s} locked {a:7.3f} polished {b:7.3f} mHa [{row['seconds']:.0f}s]", flush=True)
        with open(guard.WORK / "onebody_trees.jsonl", "a") as o:
            o.write(json.dumps(row) + "\n")
