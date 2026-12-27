# SPDX-License-Identifier: Apache-2.0
"""Progressive-freezing quantization (QAT) of Givens angles to brot-bit words.

Each round snaps the most sensitive still-free angles (chart metric
a_t^2 |z_a|^2, i.e. the Jacobi diagonal of the Gauss-Newton matrix) to the
nearest grid point, freezes them, and re-optimizes every remaining continuous
parameter (free angles and all weights) with LM-CG. After the last round all
angles sit on the grid; exact discrete moves (``discrete.py``) then polish.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .core import Kernels, decode_np
from .discrete import DiscretePolisher
from .lm import LMSolver


def snap(theta, brot):
    step = math.pi / (1 << (brot - 1))
    return np.rint(theta / step) * step


def progressive_freeze(K: Kernels, theta, w, edges, brot=7,
                       schedule=(0.2, 0.4, 0.55, 0.7, 0.8, 0.88, 0.94, 0.98, 1.0),
                       lm_steps=30, cg_iters=30, order="sensitive", log=print, final_lm=40):
    S = LMSolver(K, theta, w, edges)
    step = math.pi / (1 << (brot - 1))
    frozen = torch.zeros_like(S.th, dtype=torch.bool)
    total = frozen.numel()
    t0 = time.time()
    for frac in schedule:
        target = int(round(frac * total))
        k = target - int(frozen.sum())
        if k > 0:
            if order == "sensitive":
                score = S.Dth.clone()
            elif order == "easy":
                dist = (S.th - torch.round(S.th / step) * step) ** 2
                score = -(S.Dth * dist)
            else:
                score = torch.rand_like(S.th)
            score[frozen] = -float("inf")
            idx = torch.topk(score.reshape(-1), k).indices
            th = S.th.clone().reshape(-1)
            th[idx] = torch.round(th[idx] / step) * step
            fz = frozen.reshape(-1).clone()
            fz[idx] = True
            frozen = fz.reshape(frozen.shape)
            S.free_th = (~frozen).to(S.th.dtype)
            S.set_theta(th.reshape(S.th.shape))
            e_snap = S.error2()
        S.run(steps=lm_steps if frac < 1.0 else final_lm, cg_iters=cg_iters, log_every=0)
        log(f"  QAT frac={frac:.2f} frozen={int(frozen.sum())}/{total} snap->{e_snap:.6f} "
            f"lm->{S.error2():.6f} ({time.time() - t0:.0f}s)")
    th, w = S.numpy()
    words = np.mod(np.rint(th / step).astype(np.int64), 1 << brot)
    return words, w


def polish(K: Kernels, words, w, edges, brot=7, rounds=20, sweeps_per_round=6, lm_w_steps=10,
           log=print, deltas=(-1, 1), frac=0.3, time_limit=None):
    t0 = time.time()
    P = DiscretePolisher(K, words, w, edges, brot)
    log(f"  polish start error_2={P.error2():.6f}")
    for rnd in range(rounds):
        nimp = 0
        for _ in range(sweeps_per_round):
            real, k = P.sweep(frac=frac, deltas=deltas)
            nimp += k
            if k == 0:
                break
        # refit weights with angles fixed
        wds, wv = P.numpy()
        S = LMSolver(K, wds * (math.pi / (1 << (brot - 1))), wv, edges, fix_theta=True)
        S.run(steps=lm_w_steps, cg_iters=30, log_every=0)
        _, w_new = S.numpy()
        P.w = torch.tensor(w_new, device=K.device, dtype=torch.float32)
        P.refresh()
        log(f"  polish round {rnd}: moves={nimp} error_2={P.error2():.6f} ({time.time() - t0:.0f}s)")
        if nimp == 0:
            break
        if time_limit and time.time() - t0 > time_limit:
            break
    return P.numpy()


def annealed_quantize(K: Kernels, theta, w, edges, brot=7, lam0=1e-2, growth=2.0, rounds=24,
                      steps_per_round=10, cg_iters=30, log=print, retarget_every=1):
    """Soft quantization: penalty lam * sum Dth (theta - grid(theta))^2, lam grows.

    Angles slide continuously toward grid points while every other parameter
    compensates; the penalty is measured in loss units through the Jacobi
    diagonal Dth.  Ends with a hard snap and a weight-only LM refit.
    """
    S = LMSolver(K, theta, w, edges)
    step = math.pi / (1 << (brot - 1))
    t0 = time.time()
    lam = lam0
    for rnd in range(rounds):
        for sub in range(max(1, steps_per_round // retarget_every)):
            S.tgt_th = torch.round(S.th / step) * step
            S.pen_th = lam * S.Dth
            S.run(steps=retarget_every, cg_iters=cg_iters, log_every=0)
        dist = (S.th - torch.round(S.th / step) * step).abs() / step
        snapped = S.th.clone()
        snapped = torch.round(snapped / step) * step
        # quick look at the hard-snap error
        u = K.decode(snapped, S.edges)
        e_snap = K.error2(u, S.w).item()
        log(f"  anneal rnd {rnd}: lam={lam:.2e} error_2={S.error2():.6f} hard-snap={e_snap:.6f} "
            f"mean|dist|={float(dist.mean()):.3f} max={float(dist.max()):.3f} ({time.time() - t0:.0f}s)")
        lam *= growth
    th = (torch.round(S.th / step) * step).double().cpu().numpy()
    _, wv = S.numpy()
    S2 = LMSolver(K, th, wv, edges, fix_theta=True)
    S2.run(steps=40, cg_iters=30, log_every=0)
    _, w2 = S2.numpy()
    words = np.mod(np.rint(th / step).astype(np.int64), 1 << brot)
    log(f"  anneal final snapped+w-refit error_2={S2.error2():.6f}")
    return words, w2
