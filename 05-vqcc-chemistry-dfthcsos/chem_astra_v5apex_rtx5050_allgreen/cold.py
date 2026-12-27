#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
# Modified 2026 by V5-APEX contributors
import gc
from apex import np, t, tensor, Engine
def score(raw, u, w, tie):
    y = tensor(u,w,tie)
    return float(1000*np.linalg.norm(y.T@y-raw.M))


def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()


def warm(raw,native,tie,edges,u,w,log):
    """Cone curvature includes the Jacobian of the squared weights."""
    c = w.shape[-1]
    eng = Engine(raw,tie,edges,c,native,log,cone=True)
    u,q,steps = eng.solve(u,np.sqrt(w),7600,"positive",gamma=0.,beta=0.,check=True)
    w = q*q
    if steps!=7600 or w.min()<0.:
        raise ArithmeticError("positive warmup incomplete")
    log("cone",stage=True,steps=steps,evals=eng.calls,e_c_mHa=score(raw,u,w,tie),
        min_weight=w.min(),copy_tax=.5*np.sum(abs(w).sum(1)**2-w.sum(1)**2),
        max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,anchors=eng.anchors)
    return u,w


