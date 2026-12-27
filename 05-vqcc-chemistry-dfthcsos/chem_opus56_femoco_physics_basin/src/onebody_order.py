# SPDX-License-Identifier: Apache-2.0
"""Locking order of the one-body angles: e1 against `order`, tree and bits.

Usage: onebody_order.py <submission.npz> <brot> <tree,tree,...> <order,order,...> [share]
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

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
path, brot = sys.argv[1], int(sys.argv[2])
share = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
z = np.load(path)
base = np.load(guard.WORK / "hamiltonian.npz")["base"]
w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
W = np.asarray(z["H2_I"], float) - w.sum(1)
h = base - tr.unpack(W.ravel() @ tr.factors(u, w))
named = {"default": np.array(tr.DEFAULT_TREE), "starter": trees.starter(), "own": z["tree_edges"]}
for tree in sys.argv[3].split(","):
    for order in map(float, sys.argv[4].split(",")):
        t0 = time.time()
        one = tr.OneBody(h, named[tree] if tree in named else np.load(guard.WORK / f"{tree}.npy"), brot)
        a = 1e3 * one.run(share, order=order)
        t1 = time.time()
        b = 1e3 * one.polish()
        row = dict(path=path, brot=brot, tree=tree, order=order, share=share, locked=a, polished=b, seconds=time.time() - t0)
        print(f"brot {brot} tree {tree:8s} order {order:.2f} share {share}: locked {a:7.3f} polished {b:7.3f} mHa  [{t1 - t0:.0f}+{time.time() - t1:.0f}s]", flush=True)
        with open(guard.WORK / "onebody_order.jsonl", "a") as o:
            o.write(json.dumps(row) + "\n")
