# SPDX-License-Identifier: Apache-2.0
"""Device check without a GPU: every GPU stage of the training script on fake CUDA tensors.

Fake tensors carry shape, type and device but no data. An operation that mixes CPU and CUDA operands
raises an error here exactly where a real CUDA run would. Values are meaningless.
"""
import guard

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
assert not torch.cuda.is_available()

NP = {torch.float32: np.float32, torch.float64: np.float64, torch.int64: np.int64, torch.bool: np.bool_}
seen = set()


def numpy(self, force=False):
    assert self.device.type == "cpu", "numpy() on a CUDA tensor"
    return np.zeros(tuple(self.shape), NP[self.dtype])


FakeTensor.__float__ = lambda self: 1.0
FakeTensor.__int__ = lambda self: 1
FakeTensor.__bool__ = lambda self: False
FakeTensor.numpy = numpy

ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
edges = np.array(tr.DEFAULT_TREE)
dev = torch.device("cuda")
with FakeTensorMode(allow_non_fake_inputs=True), tempfile.TemporaryDirectory() as tmp:
    try:  # control: the mode must reject mixed operands
        torch.zeros(3, device=dev) + torch.zeros(3)
        raise SystemExit("the fake mode does not detect device mismatches")
    except RuntimeError as err:
        print("control:", str(err)[:110])
    fit = tr.Fit(ham, (3, 63, 26), edges, dev, 7)
    print("rows on", fit.theta.device, "target on", fit.M.device)
    tr.cold_start(ham, fit, 0)
    for price, noise in ((0.0, 0.0), (1.2e-6, 0.0), (1.2e-6, 2e-4)):
        fit.price, fit.noise = price, noise
        fit.linearize()
        fit.step(itmax=9)
        fit.relax(2, 9, 1e-3)
    tr.retree(fit, edges)
    leaf = tr.leaf_curvature(fit)
    print("leaf curvature on", leaf.device)
    tr.rounding_forecast(fit)
    tr.tree_search(leaf, edges)
    fit.noise = 0.0
    fit.linearize()
    fit.lock(500)
    fit.step(itmax=9)
    fit.free_soft(100)
    fit.step(itmax=9)
    fit.words()
    tr.save(Path(tmp) / "state.npz", fit, "lock")
    fit.moving = False
    fit.linearize()
    fit.solve(torch.zeros_like(fit.diag), 1e-6, 9, 0.03)
    print("w on", fit.w.device, "frozen on", fit.frozen.device)
print("no device mismatch in cold_start, linearize, solve, retract, step, tree search, retree, lock, free_soft, words and save")
