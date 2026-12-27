"""Small L-BFGS with an optional diagonal metric and a safeguarded line search.

Kept separate from scipy so that (i) the metric can be refreshed without losing the
curvature memory's validity (memory is reset at every refresh), and (ii) noisy float32
objective values cannot make it abort: a failed line search just shrinks the step.
"""
from __future__ import annotations

import numpy as np


def lbfgs(fg, x0, iters=500, mem=30, metric=None, refresh=150, callback=None, c1=1e-4, max_ls=8, f_tol=0.0):
    """fg(x) -> (f, g).  metric(x) -> positive diagonal D (preconditioner, H0 ~ D)."""
    x = x0.copy()
    f, g = fg(x)
    S, Y, rho = [], [], []
    D = metric(x) if metric is not None else np.ones_like(x)
    step0 = None
    hist = [f]
    for it in range(1, iters + 1):
        if metric is not None and it % refresh == 0:
            D = metric(x)
            S, Y, rho = [], [], []
        q = g.copy()
        alpha = []
        for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
            a = r * np.dot(s, q)
            alpha.append(a)
            q -= a * y
        if S:
            y, s = Y[-1], S[-1]
            gamma = np.dot(s, y) / max(np.dot(y, D * y), 1e-300)
            z = gamma * D * q
        else:
            z = D * q
            z *= (step0 or 0.05 * np.linalg.norm(x) / max(np.linalg.norm(z), 1e-300))
        for (s, y, r), a in zip(zip(S, Y, rho), reversed(alpha)):
            b = r * np.dot(y, z)
            z += s * (a - b)
        d = -z
        gd = float(np.dot(g, d))
        if gd >= 0:
            d = -D * g
            gd = float(np.dot(g, d))
            S, Y, rho = [], [], []
        t = 1.0
        ok = False
        for _ in range(max_ls):
            x1 = x + t * d
            f1, g1 = fg(x1)
            if np.isfinite(f1) and f1 <= f + c1 * t * gd:
                ok = True
                break
            # quadratic interpolation, clipped
            denom = 2.0 * (f1 - f - gd * t) if np.isfinite(f1) else 0.0
            tn = -gd * t * t / denom if denom > 0 else 0.5 * t
            t = float(np.clip(tn, 0.1 * t, 0.5 * t))
        if not ok:
            S, Y, rho = [], [], []
            step0 = 0.2 * (step0 or 1.0)
            if callback is not None:
                callback(it, x, f, ok=False)
            continue
        s = x1 - x
        y = g1 - g
        sy = float(np.dot(s, y))
        if sy > 1e-12 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            S.append(s)
            Y.append(y)
            rho.append(1.0 / sy)
            if len(S) > mem:
                S.pop(0)
                Y.pop(0)
                rho.pop(0)
        x, f, g = x1, f1, g1
        hist.append(f)
        if callback is not None and callback(it, x, f, ok=True):
            break
        if f_tol and len(hist) > 100 and hist[-100] - f < f_tol * abs(f):
            break
    return x, f, g
