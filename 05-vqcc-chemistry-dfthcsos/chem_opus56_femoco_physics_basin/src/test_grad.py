# SPDX-License-Identifier: Apache-2.0
"""Gradient checks of train_femoco_sub190m.py in float64 at a perturbed small problem."""
import guard

import importlib.util

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
tr.F32 = torch.float64
z = np.load(guard.WORK / "cont-cold43.npz")
ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
B = 40
w = z["w"][:2, :B, :12].copy()
th = np.concatenate([z["theta"][:B], z["theta"][127 : 127 + B]])
fit = tr.Fit(ham, w.shape, z["edges"], torch.device("cpu"), 7)
rng = np.random.default_rng(1)
fit.theta = torch.as_tensor(th + 0.02 * rng.standard_normal(th.shape))
fit.w = torch.as_tensor(w + 0.05 * rng.standard_normal(w.shape))
dt, dw = torch.as_tensor(rng.standard_normal(th.shape)), torch.as_tensor(rng.standard_normal(w.shape))
for price, noise in ((0.0, 0.0), (1e-2, 0.0), (0.0, 1.0)):
    fit.price, fit.noise = price, noise
    fit.linearize()
    an = float((fit.gt * dt).sum() + (fit.gw * dw).sum())
    for h in (1e-5, 1e-6, 1e-7):
        fd = (fit.merit(fit.theta + h * dt, fit.w + h * dw)["val"] - fit.merit(fit.theta - h * dt, fit.w - h * dw)["val"]) / (4 * h)
        print(f"price {price} noise {noise} h {h}: finite difference {fd:.10f} analytic {an:.10f} rel {abs(fd / an - 1):.1e}")
at, aw = fit.curvature(dt, dw)
print("curvature is positive:", float((at * dt).sum() + (aw * dw).sum()) > 0)
