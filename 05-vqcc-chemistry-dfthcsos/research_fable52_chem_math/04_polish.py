"""Polish an existing continuous checkpoint with our independent CPU optimiser.

Purpose: decide 'optimizer artifact or capacity?' for the stalled shapes.  If an independent quasi-Newton
method with exact weight solves, started AT the reported optimum, cannot move e2 by more than a few percent,
the reported value is a (local) capacity of the shape and not a trainer failure.

usage: python 04_polish.py <tag> [iters] [rounds]      tag e.g. s15_63_28 (wave-12 screening checkpoints)
"""
import sys
import time
from pathlib import Path

import numpy as np

import fx_common as fx
import fx_train
import importlib

diag = importlib.import_module("03_checkpoint_diagnostics")

tag = sys.argv[1]
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 2

m = fx.build_mpack()
if tag.startswith("@"):
    name, p = tag[1:].split("=", 1)
    v0, w0 = diag.load_ckpt(Path(p))
else:
    e, f = diag.best_screen(tag)
    name = f.stem
    v0, w0 = diag.load_ckpt(f)

# sanity: analytic gradient vs finite differences on a few coordinates
tgt = fx_train.LowRankTarget(800)
tr = fx_train.Trainer(tgt, *w0.shape)
x = tr.join(fx.unit(v0), w0)
l0, g0 = tr.loss_grad(x)
rng = np.random.default_rng(0)
errs = []
for _ in range(3):                                   # directional finite differences (robust near an optimum)
    d = rng.normal(size=x.size)
    d *= 1.0 / np.linalg.norm(d)
    h = 1e-4
    fd = (tr.loss_grad(x + h * d)[0] - tr.loss_grad(x - h * d)[0]) / (2 * h)
    errs.append(abs(fd - g0 @ d) / (abs(fd) + abs(g0 @ d) + 1e-9))
print(f"[{name}] gradient check max rel err {max(errs):.2e}; |grad| = {np.linalg.norm(g0):.3e}; low-rank e2 {tr.e_mha(l0):.4f} mHa", flush=True)

v, w, hist = fx_train.train(m, v0, w0, iters=iters, rounds=rounds, tag=name, target=tgt)
out = {"tag": name, "shape": list(w0.shape), "e_start_mHa": 1e3 * fx.e2_of(m, fx.unit(v0), w0),
       "e_final_mHa": 1e3 * fx.e2_of(m, v, w), "history": hist, "gradcheck": max(errs)}
(fx.HERE / "ckpt").mkdir(exist_ok=True)
np.savez(fx.HERE / "ckpt" / f"polish_{name}.npz", V=v, W=w, err2=out["e_final_mHa"] * 1e-3)
fx.dump_json(fx.HERE / "results" / f"04_polish_{name}.json", out)
print(out, flush=True)
