# SPDX-License-Identifier: Apache-2.0
"""Candidate trees with nearly the same two-body price, ranked by the one-body error they allow.

h1' at the exact tensor (base + M dens) is known before any fit, so this needs only the FCIDUMP and
pooled cold rows. Every line: forecast two-body ratio to the starter tree, measured 7-bit e1.
"""
import guard
import femoco as f
import trees
import tree_search

import importlib.util
import json
import time

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
h = ham["base"] + tr.unpack(ham["M"] @ ham["dens"])
names = ["9_127_45", "10_127_41", "11_127_37", "12_127_36"]
z = [np.load(guard.WORK / f"fit-{n}.npz") for n in names]
u, s = np.concatenate([a["u"] for a in z]), np.concatenate([a["s"] for a in z])
H = lambda e: f.amplitudes(u, e) ** 2 * 4 * s[:, None] ** 2
price = lambda e: float((H(e) / (1 + (H(e) / tr.H0) ** (1 - tr.POW))).sum())
base = price(trees.starter())
cand = {"starter": trees.starter(), "pow-pooled": np.load(guard.WORK / "tree-pow-pooled.npy"), "sat-15_127_28": np.load(guard.WORK / "tree-sat-15_127_28.npy"),
        "sat1e-04-cold43": np.load(guard.WORK / "tree-sat1e-04-cold43.npy")}
starts = [trees.starter(), cand["sat1e-04-cold43"], f.load_table(f.TABLES["cold43"])["edges"]]
for seed in range(1, 6):
    e, _ = tree_search.search(u, s, sat=-tr.POW, floor=1e-9, start=starts[seed % 3], kicks=5, seed=10 + seed)
    cand[f"pow-seed{seed}"] = e
    np.save(guard.WORK / f"tree-pow-seed{seed}.npy", e)
for tag, e in cand.items():
    print(f"{tag:18s} two-body ratio {(price(e) / base) ** 0.5:.4f}", flush=True)
for tag, e in cand.items():
    t0 = time.time()
    one = tr.OneBody(h, np.asarray(e), 7)
    a = 1e3 * one.run(0.12)
    row = dict(tree=tag, ratio=(price(e) / base) ** 0.5, e1=a, seconds=time.time() - t0)
    print(row, flush=True)
    with open(guard.WORK / "tree_candidates.jsonl", "a") as o:
        o.write(json.dumps(row) + "\n")
