# SPDX-License-Identifier: Apache-2.0
"""One-body error at 7 and 6 bits for the exact h1' of locked tables, on three trees, and the effect of
the offsets: SOS-optimal offsets, and the same after `absorb` rounds.

Usage: onebody_test.py <locked table> [brot ...]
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

name, bits = sys.argv[1], [int(x) for x in sys.argv[2:]] or [7, 6]
z = np.load(guard.WORK / f"{name}.npz")
ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
w = np.asarray(z["w"], float)
R, B, C = w.shape
k = tr.Kernel(torch.device("cpu"), z["edges"])
u = k.rows(torch.as_tensor(z["words"] * 2 * np.pi / 2 ** int(z["brot"])), False)[0].numpy().reshape(R, B, 76)
y = tr.factors(u, w)
W, x = tr.offsets(ham, y, (R, B, C), ham["dens"])
h = ham["base"] - tr.unpack(W.ravel() @ y)
ev = np.linalg.eigvalsh(h)
print(name, "|h1'|_F", np.linalg.norm(h), "|base|_F", np.linalg.norm(ham["base"]), "lambda_h1", abs(ev).sum(), "positive", int((ev > 0).sum()), flush=True)
out = []
for brot in bits:
    for tag, e in (("default", np.array(tr.DEFAULT_TREE)), ("starter", trees.starter()), ("own", z["edges"])):
        t0 = time.time()
        one = tr.OneBody(h, e, brot)
        th = one.theta.numpy()
        naive = 1e3 * one.value(torch.as_tensor(np.rint(th / one.grid) * one.grid))[0] ** 0.5
        a = 1e3 * one.run()
        t1 = time.time()
        b = 1e3 * one.polish()
        out.append(dict(table=name, brot=brot, tree=tag, naive=naive, locked=a, polished=b, seconds=time.time() - t0))
        print(f"brot {brot} tree {tag:8s} rounded {naive:8.2f}  locked {a:7.3f}  polished {b:7.3f} mHa  {t1 - t0:.0f}+{time.time() - t1:.0f}s", flush=True)
with open(guard.WORK / "onebody.jsonl", "a") as o:
    o.writelines(json.dumps(r) + "\n" for r in out)
