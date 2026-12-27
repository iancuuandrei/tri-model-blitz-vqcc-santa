# SPDX-License-Identifier: Apache-2.0
"""Continuous fit of a new shape from random rows (raw FCIDUMP only), with the training script's method:
damped Gauss-Newton, constant damping in angle space, vector retraction, Kronecker-preconditioned weights.

Usage: coldfit.py R,B,C <seconds> [seed] [tree]      writes work/cont-c<R>_<B>_<C>.npz (resumes from it)
"""
import femoco as f
import gn
import guard
import kern

import json
import sys
import time

import numpy as np

shape = tuple(int(x) for x in sys.argv[1].split(","))
seconds = float(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
edges = np.load(guard.WORK / f"{sys.argv[4] if len(sys.argv) > 4 else 'tree-default'}.npy")
R, B, C = shape
K = R * C
out = guard.WORK / f"cont-c{R}_{B}_{C}.npz"
ref = f.Ref()
prob = gn.Problem(ref, edges)
t0, cg, start_step = time.time(), 0, 0
if out.exists():
    z = np.load(out)
    theta, w, damp, cg, start_step = z["theta"], z["w"], float(z["damp"]), int(z["cg"]), int(z["step"])
    t0 -= float(z["seconds"])
else:
    rng = np.random.default_rng(seed)
    d = np.load(guard.WORK / "eigval.npy")[:K]
    v = np.load(guard.WORK / "eigvec32.npy", mmap_mode="r")[:, :K]
    q = np.linalg.qr(rng.standard_normal((K, K)))[0]
    y = (q * np.sqrt(d.clip(0))) @ np.asarray(v, float).T
    u = f.unit(rng.standard_normal((R * B, f.N)))
    P = f.projectors(u).reshape(R, B, f.DIM)
    w = np.stack([np.linalg.solve(P[r] @ P[r].T + 1e-3 * np.eye(B), P[r] @ y[r * C : (r + 1) * C].T) for r in range(R)])
    theta = f.angles_of(u, edges)
    del P, y, q
    damp = 1e-1
val, (gt, gw) = prob.value(theta, w, grad=True)
print(f"start e2 {1e3 * val**0.5:.2f} mHa, K {K}, angles {theta.size}", flush=True)
step, begin, free = start_step, time.time(), np.ones(theta.shape, bool)
hist = []


def save():
    np.savez(out, theta=theta, w=w, edges=edges, e2=val**0.5, damp=damp, cg=cg, step=step, seconds=time.time() - t0)
    s = prob.diagonal()[1]
    np.save(guard.WORK / f"s-c{R}_{B}_{C}.npy", s.astype(float))


while time.time() - begin < seconds:
    step += 1
    diag = prob.diagonal()[0]
    wfac = prob.weight_factors()
    mean = float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
    ok = False
    for _ in range(6):
        add, mw = damp + 1e-6 * diag, mean * (1e-7 + damp)
        xt, xw, k = gn.pcg(prob, -gt, -gw, free, diag, wfac, add, mw, 0.03, 20 if step <= 15 else 40 if step <= 40 else 70)
        cg += k + 1
        at, aw = prob.curvature(xt, xw)
        model = -2 * float(np.sum(gt * xt) + np.sum(gw * xw)) - float(np.sum(at * xt) + np.sum(aw * xw))
        th, ww = gn.retract(theta, xt, edges), w + xw
        new = prob.value(th, ww)[0]
        gain = (val - new) / max(model, 1e-30)
        if gain > 0:
            ok = True
            break
        damp = min(damp * 8.0, 10.0)
    if not ok:
        print("no acceptable step")
        break
    rel = 1 - new / val
    theta, w = th, ww
    val, (gt, gw) = prob.value(theta, w, grad=True)
    damp = float(np.clip(damp * (0.4 if gain > 0.8 else 1.0 if gain > 0.4 else 2.5), 1e-9, 10.0))
    hist.append((cg, 1e3 * val**0.5))
    if step <= 5 or step % 5 == 0:
        print(f"step {step:4d}  e2 {1e3 * val**0.5:10.4f} mHa  damp {damp:.0e}  gain {gain:.2f}  cg {cg}  {time.time() - t0:.0f}s", flush=True)
    if step % 20 == 0:
        save()
    if rel < 2e-4 and step > 60:
        break
save()
with open(guard.WORK / "coldfit.jsonl", "a") as o:
    o.write(json.dumps(dict(shape=shape, seed=seed, e2=val**0.5, steps=step, cg=cg, seconds=time.time() - t0, tail=hist[-1:])) + "\n")
print(f"RESULT {shape} continuous e2 {1e3 * val**0.5:.4f} mHa after {cg} products, {time.time() - t0:.0f}s, peak {guard.peak_gib():.2f} GiB", flush=True)
