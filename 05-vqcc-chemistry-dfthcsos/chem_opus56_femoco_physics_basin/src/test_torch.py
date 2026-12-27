# SPDX-License-Identifier: Apache-2.0
"""Unit tests of train_femoco_sub190m.py against the NumPy/C++ kernels and finite differences."""
import guard
import femoco as f
import gn
import trees
import tree_search as ts

import importlib.util
import sys
import time

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
print("import ok, peak GiB", round(guard.peak_gib(), 2), "cuda visible:", torch.cuda.is_available(), flush=True)

ref = f.Ref()
cache = guard.WORK / "hamiltonian.npz"
t0 = time.time()
ham = tr.hamiltonian(cache)
print("hamiltonian", f"{time.time() - t0:.1f}s", "M diff", abs(ham["M"] - ref.M).max(), "base diff", abs(ham["base"] - ref.base).max(), "g0 diff", float(ham["g0"]) - ref.g0, "gap at exact tensor", float(ham["gap"]), flush=True)

z = np.load(guard.WORK / "cont-cold43.npz")
fit = tr.Fit(ham, z["w"].shape, z["edges"], torch.device("cpu"), 7, tilt=False)
print("tilt that puts the gap on its floor:", tr.Fit(ham, (1, 2, 2), z["edges"], torch.device("cpu"), 7).tilt)
tr.load(guard.WORK / "cont-cold43.npz", fit)
fit.linearize()
prob = gn.Problem(ref, z["edges"])
val, (gt, gw) = prob.value(z["theta"], z["w"], grad=True)
print("e2 mHa torch", fit.e2_mha(), "numpy", 1e3 * val**0.5)
rel = lambda a, b: float(abs(np.asarray(a) - np.asarray(b)).max() / abs(np.asarray(b)).max())
print("grad rel diff", rel(fit.gt, gt), rel(fit.gw, gw), "diag", rel(fit.diag, prob.diagonal()[0]), "s2", rel(fit.s2, prob.diagonal()[1] ** 2))
rng = np.random.default_rng(0)
xt, xw = rng.standard_normal(z["theta"].shape).astype(np.float32), rng.standard_normal(z["w"].shape).astype(np.float32)
a = prob.curvature(xt, xw)
b = fit.curvature(torch.as_tensor(xt), torch.as_tensor(xw))
print("curvature rel diff", rel(b[0], a[0]), rel(b[1], a[1]))
t0 = time.time()
for _ in range(10):
    fit.curvature(torch.as_tensor(xt), torch.as_tensor(xw))
t1 = time.time()
fit.linearize()
print("curvature s", (t1 - t0) / 10, "linearize s", time.time() - t1)
u = fit.k.rows(fit.theta, False)[0]
print("encode/decode", float((fit.k.rows(fit.k.angles(u), False)[0] - u).abs().max()))

# Finite differences of the price and noise terms (their differences are far above float32 noise).
for price, noise in ((1e-3, 0.0), (0.0, fit.grid**2 / 12 * 100)):
    fit.price, fit.noise = 0.0, 0.0
    fit.linearize()
    g0 = (fit.gt.clone(), fit.gw.clone())
    fit.price, fit.noise = price, noise
    fit.linearize()
    gt, gw = fit.gt - g0[0], fit.gw - g0[1]
    dt, dw = torch.as_tensor(xt).double() * 1e-3, torch.as_tensor(xw) * 1e-3 * 0.05

    def extra(s):
        q = fit.merit(fit.theta + s * dt, (fit.w + s * dw).float())
        return q["val"] - q["e2"]

    fd = (extra(1.0) - extra(-1.0)) / 4
    print("price", price, "noise", noise, "half directional derivative fd", fd, "analytic", float((gt * dt).sum() + (gw * dw).sum()))
fit.price = fit.noise = 0.0
fit.linearize()

# Tree search against the C++ one, both under the price law (the C++ cost is the pure power).
uu, ss, _ = trees.rows_of("cold43")
leaf = torch.as_tensor(uu**2 * 4 * ss[:, None] ** 2, dtype=torch.float32)
cost = lambda e: float(tr.price_law(torch.as_tensor(f.amplitudes(uu, e) ** 2 * 4 * ss[:, None] ** 2)).sum())
t0 = time.time()
e1, c1 = tr.tree_search(leaf, trees.starter())
t1 = time.time()
e2, c2 = ts.search(uu, ss, sat=-tr.POW, floor=1e-9, start=trees.starter())
base = cost(trees.starter())
print(f"tree cost against the starter: torch {cost(e1) / base:.5f} ({t1 - t0:.1f}s), C++ {cost(e2) / base:.5f}, default tree {cost(np.array(tr.DEFAULT_TREE)) / base:.5f}")
assert {0, *(int(c) for _, c in e1)} == set(range(76)) and {0, *(c for _, c in tr.DEFAULT_TREE)} == set(range(76))
words = rng.integers(0, 128, (50, 75))
k = tr.Kernel(torch.device("cpu"), np.array(tr.DEFAULT_TREE))
mine = k.rows(torch.as_tensor(words * 2 * np.pi / 128), False)[0].numpy()
print("rows against the official decoder:", abs(mine - tr.dm.reconstruct_u_vectors(words / 64, np.array(tr.DEFAULT_TREE))).max())
print("peak GiB", round(guard.peak_gib(), 2))
