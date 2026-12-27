"""Paradigm 1, step A: minimal exact widths that pass ALL 3,133,452 inputs.

For each (degree, p) greedily shrink coefficient / operand widths while the exact integer
phase stays inside tolerance with >= 10% of tol(x_max) left for rotation synthesis.
"""
import json, sys, time
import numpy as np
import common
from poly_model import PolyConfig, evaluate

xs = common.all_x()
L, f = common.normalise(xs)
tgt, tol = common.reference()
ctx = dict(L=L, f=f, tgt=tgt, tol=tol)
NEED = 0.10 * float(tol[-1])
out = {}


def ok(cfg):
    try:
        r = evaluate(cfg, ctx)
    except AssertionError:
        return None
    return r if r["margin"] >= NEED else None


def shrink(base, fields):
    cfg = base
    for name, lo in fields:
        while getattr(cfg, name) > lo:
            trial = PolyConfig(**{**vars_of(cfg), name: getattr(cfg, name) - 1})
            if ok(trial) is None:
                break
            cfg = trial
    return cfg


def vars_of(c):
    return dict(p=c.p, deg=c.deg, W1=c.W1, W2=c.W2, h2=c.h2, W3=c.W3, h3=c.h3, G=c.G, Br=c.Br, B=c.B)


for deg, plist in ((1, (11, 12, 13)), (2, (7, 8, 9, 10)), (3, (5, 6, 7))):
    for p in plist:
        t0 = time.time()
        for Br in (25, 26):
            base = PolyConfig(p, deg, W1=24, W2=18 if deg >= 2 else 0, h2=min(13, 22 - p) if deg >= 2 else 0,
                              W3=12 if deg >= 3 else 0, h3=min(9, 22 - p) if deg >= 3 else 0, G=3, Br=Br)
            r = ok(base)
            key = f"deg{deg}_p{p}_Br{Br}"
            if r is None:
                rr = evaluate(base, ctx)
                out[key] = dict(status="FAIL", margin=rr["margin"], ratio=rr["ratio"])
                print(key, "FAIL at generous widths, ratio", round(rr["ratio"], 3), flush=True)
                continue
            order = [("G", 0), ("W3", 1), ("h3", 1), ("W2", 1), ("h2", 1), ("W1", 4)]
            order = [o for o in order if getattr(base, o[0]) > 0]
            cfg = shrink(base, order)
            r = evaluate(cfg, ctx)
            out[key] = dict(status="PASS", **vars_of(cfg), margin=r["margin"], ratio=r["ratio"],
                            worst_x=r["worst_x"], n_rot=r["n_rot"], c_rot=r["c_rot"], A0_bits=r["A0_bits"])
            print(key, {k: v for k, v in out[key].items() if k not in ("status",)}, round(time.time() - t0, 1), flush=True)

json.dump(out, open("exp1_poly_accuracy.json", "w"), indent=1)
