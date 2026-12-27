# SPDX-License-Identifier: Apache-2.0
"""Price of locking an angle, by stiffness: R_ii^2 / H_ii from staged rounding on the linear model."""
import femoco as f, gn, guard, anneal
import json, sys, time
import numpy as np

F4 = np.float32


def curve(ref, name, tree, first=256, growth=1.45, itmax=90, seed=1, reps=1):
    th, w, e, _ = anneal.start(name, tree)
    prob = gn.Problem(ref, e)
    prob.value(th, w, grad=True)
    H = prob.diagonal()[0]
    wfac = prob.weight_factors()
    step = 2 * np.pi / 128
    order = np.argsort(-H.ravel())
    sizes, s = [], first
    while sum(sizes) < H.size:
        sizes.append(min(int(s), H.size - sum(sizes)))
        s *= growth
    mw = 1e-8 * float(np.mean([4 * a.mean() * c.mean() for a, _, c, _ in wfac]))
    mt = 1e-7 * H + 1e-11
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-0.5, 0.5, H.size).astype(F4) * step
    xt, xw = np.zeros(H.size, F4), np.zeros(w.shape, F4)
    free = np.ones(H.size, bool)
    out, prev, at = [], 0.0, 0
    for n in sizes:
        part = order[at : at + n]
        at += n
        xt[part] += noise[part]
        free[part] = False
        gt, gw = prob.curvature(xt.reshape(H.shape), xw)
        dt, dw, k = gn.pcg(prob, -gt, -gw, free.reshape(H.shape), H, wfac, mt, mw, 0.01, itmax)
        xt += dt.ravel()
        xw += dw
        e2 = prob.step_norm(xt.reshape(H.shape), xw)
        out.append(dict(upto=at, H=float(H.ravel()[part].mean()), error=float(e2**0.5), price=float((e2 - prev) / (H.ravel()[part].sum() * step**2 / 12)), cg=k))
        prev = e2
    return out


if __name__ == "__main__":
    ref = f.Ref()
    path = guard.WORK / "stagecurve.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for arg in sys.argv[1:]:
        name, tree = arg.split(":")
        t0 = time.time()
        c = curve(ref, name, tree)
        res[arg] = c
        print(f"{arg}  final {1e3 * c[-1]['error']:.2f} mHa  [{time.time() - t0:.0f}s]")
        print("   upto  " + " ".join(f"{r['upto']:7d}" for r in c))
        print("   H     " + " ".join(f"{r['H']:7.0e}" for r in c))
        print("   mHa   " + " ".join(f"{1e3 * r['error']:7.2f}" for r in c))
        print("   price " + " ".join(f"{r['price']:7.3f}" for r in c), flush=True)
        path.write_text(json.dumps(res, indent=2))
