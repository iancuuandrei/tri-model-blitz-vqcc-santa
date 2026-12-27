# SPDX-License-Identifier: Apache-2.0
"""Why does the full homotopy step fail? Compare predicted and actual change, term by term."""
import femoco as f, gn, guard, anneal
import numpy as np

ref = f.Ref()
th, w, e, _ = anneal.start("cold43", "hub43")
H = anneal.Homotopy(ref, th, w, e, 7, log=lambda s: print(s, flush=True))
stages, early, tau0, knee, tau1, c, p, cap = 150, 0.55, 2.0, 1e-2, 1e-6, 0.02, 1.5, 8.0
n = int(stages * early)
taus = np.r_[np.geomspace(tau0, knee, n, endpoint=False), np.geomspace(knee, tau1, stages - n)]
for k in range(66):
    h = H.diag * np.minimum(cap, c * (H.diag / taus[k]) ** p)
    cuts = H.cuts
    H.stage(h, 25)
    H.lock(H.diag * np.minimum(cap, c * (H.diag / taus[k]) ** p), 0.5, 0.05)
print("state after 66 stages: e2", 1e3 * H.val**0.5, "cuts", H.cuts, "frozen", int(H.frozen.sum()))
h = H.diag * np.minimum(cap, c * (H.diag / taus[66]) ** p)
off = H.offset(H.theta)
before_pen = h * off**2
wfac = H.prob.weight_factors()
mw = 1e-7 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
print("damping: constant per angle (limits travel) plus a little of the diagonal")
print("  const   mix   cg   model      retract    additive   hybrid     max|x| rad  share|x|>0.3")
for const in (0.0, 1e-9, 1e-8, 1e-7, 1e-6):
    for mix in (1e-6, 1e-2):
        add = h + const + mix * H.diag + 1e-13
        xt, xw, k = gn.pcg(H.prob, -(H.gt + h * off), -H.gw, ~H.frozen, H.diag, wfac, add, mw, 0.05, 40)
        At, Aw = H.prob.curvature(xt, xw)
        lin = 2 * float(np.sum(H.gt * xt) + np.sum(H.gw * xw)) + float(np.sum(At * xt) + np.sum(Aw * xw))
        pen = float(np.sum(h * ((off + xt) ** 2 - off**2)))
        t_r = gn.retract(H.theta, xt, H.edges, H.frozen)
        t_a = H.theta + xt
        # Hybrid: pulled angles take their additive value, the rest the re-encoded one, where both agree to within half a radian.
        close = abs(t_r - t_a) < 0.5
        t_h = np.where((h > 0.05 * H.diag) & close, t_a, t_r)
        base = H.val + before_pen.sum()
        res = [H.merit(x, H.w + xw, h) - base for x in (t_r, t_a, t_h)]
        print(f"{const:7.0e} {mix:7.0e} {k:3d} {lin + pen:+.2e}  " + "  ".join(f"{r:+.2e}" for r in res) + f"  {abs(xt).max():8.2f}  {(abs(xt) > 0.3).mean():.4f}")