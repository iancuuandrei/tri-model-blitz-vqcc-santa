# SPDX-License-Identifier: Apache-2.0
"""Unlock a random part of the one-body angles, re-converge, lock again, keep improvements.

Usage: onebody_lns.py <one-*.npz with words, h, ev, edges, brot> <seconds per rule>
"""
import guard

import importlib.util
import json
import math
import sys
import time

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

z = np.load(guard.WORK / f"{sys.argv[1]}.npz")
print({k: z[k].shape for k in z.files})
budget = float(sys.argv[2])
sub = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
base = np.load(guard.WORK / "hamiltonian.npz")["base"]
w, u = np.asarray(sub["W"], float), np.asarray(sub["U"], float)
W = np.asarray(sub["H2_I"], float) - w.sum(1)
h = base - tr.unpack(W.ravel() @ tr.factors(u, w))
words, edges = z["words"], np.array(tr.DEFAULT_TREE)


def pick(rule, one, rng):
    kind, frac = rule
    if kind == "any":
        return torch.as_tensor(rng.random((76, 75)) < frac)
    if kind == "rows":
        m = np.zeros((76, 75), bool)
        m[rng.permutation(76)[: max(1, int(round(frac * 76)))]] = True
        return torch.as_tensor(m)
    _, T = one.k.rows(one.theta)
    H = (one.ev[:, None].abs() * T.norm(dim=2)).numpy()
    p = 1.0 / (H + np.quantile(H, 0.3))  # soft angles more often
    return torch.as_tensor(rng.random((76, 75)) < np.minimum(1.0, p * frac * 5700 / p.sum()))


for rule in (("any", 0.05), ("any", 0.1), ("any", 0.2), ("rows", 0.1), ("soft", 0.1)):
    rng = np.random.default_rng(0)
    one = tr.OneBody(h, edges, 7)
    one.theta = torch.as_tensor(words * one.grid)
    best, t0, n, ok = one.value(one.theta)[0], time.time(), 0, 0
    first = best
    while time.time() - t0 < budget:
        keep = one.theta.clone()
        one.frozen = ~pick(rule, one, rng)
        one.damp = 1e-6
        for _ in range(3):
            if not one.step():
                break
        while not bool(one.frozen.all()):
            free = int((~one.frozen).sum())
            u1, T = one.k.rows(one.theta)
            th = torch.where(one.frozen, one.theta, one.k.angles(u1))
            H = torch.where(one.frozen, -1.0, one.ev[:, None] ** 2 * (T * T).sum(2)).ravel()
            one.frozen.view(-1)[torch.argsort(H, descending=True)[: max(8, int(0.25 * free))]] = True
            one.theta = torch.where(one.frozen, torch.round(th / one.grid) * one.grid, th)
            for _ in range(2):
                if bool(one.frozen.all()) or not one.step():
                    break
        new, n = one.value(one.theta)[0], n + 1
        if new < best:
            best, ok = new, ok + 1
        else:
            one.theta = keep
    row = dict(rule=rule, start=1e3 * math.sqrt(first), end=1e3 * math.sqrt(best), tries=n, accepted=ok, seconds=time.time() - t0)
    print(row, flush=True)
    with open(guard.WORK / "onebody_lns.jsonl", "a") as o:
        o.write(json.dumps(row) + "\n")
