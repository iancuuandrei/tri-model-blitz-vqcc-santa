"""t04 -- the quantisation problem as a closest-vector problem: exact reduced Gauss-Newton Hessian on the lab.

Builds, at a converged tied basin, the dense GN Hessian in (theta, W), eliminates W exactly (Schur complement
S = H_tt - H_tw H_ww^+ H_wt : 'reduced Hessian' = cost of an angle displacement after the optimal weight response)
and evaluates, in the quadratic model  excess f = 1/2 d^T S d  with grid step D:

  naive rounding, no refit        E = D^2/24 tr(H_tt)
  naive rounding + exact refit    E = D^2/24 tr(S)
  Babai / OBQ / GPTQ in order pi  E = D^2/24 sum_i d_i(pi),   d_i = Cholesky pivots of S in reversed lock order
  sphere (existence) bound        E >= n/(n+2) V_n^(-2/n) D^2 det(S/2)^(1/n)

plus the one-shot linear Babai point evaluated on the TRUE non-linear objective (after exact weight re-solve).
RAM: peak ~ 260 MB (H_ww 104 MB + V 80 MB + H_tt 61 MB).

usage: python t04_lattice.py BASIN bits
"""
import sys
import time
from math import lgamma, log, pi

import tlab as T
import numpy as np
from scipy.linalg import cholesky, solve_triangular

basin = sys.argv[1]
bits = int(sys.argv[2])
z = np.load(T.CACHE / f"basin_{basin}.npz")
m = T.load_m(24)
md = T.Model(m, z["tie"], z["W"].shape[2])
ch = T.Chart(T.balanced_tree(md.n), bits)
U0, W0 = z["U"], z["W"]
th0 = ch.encode(U0)
e_cont = md.e2(U0, W0)
PT = T.ProbTheta(md, ch)
x = PT.join(th0, W0)
f0, g0, cache = PT.fg(x)
nth, nw = PT.nth, md.nw
D = ch.step
out = {"basin": basin, "bits": bits, "e_cont_mHa": e_cont, "n_theta": nth, "n_w": nw, "grad_norm": float(np.linalg.norm(g0))}
mha = lambda excess: 1e3 * float(np.sqrt(max(excess, 0.0)))
t0 = time.time()

# ---- H_ww and its Cholesky factor (ridge on the O(C) gauge null space)
Hww = np.empty((nw, nw))
v = np.zeros(nth + nw)
for j in range(nw):
    v[nth + j] = 1.0
    Hww[:, j] = PT.hv(x, cache, v)[nth:]
    v[nth + j] = 0.0
Hww = 0.5 * (Hww + Hww.T)
ridge = 1e-10 * float(np.trace(Hww)) / nw
Hww[np.diag_indices(nw)] += ridge
L = cholesky(Hww, lower=True, overwrite_a=True)
del Hww
print(f"H_ww factored, {time.time() - t0:.0f}s", flush=True)

# ---- theta columns
Htt = np.empty((nth, nth))
V = np.empty((nw, nth))
for i in range(nth):
    v[i] = 1.0
    col = PT.hv(x, cache, v)
    v[i] = 0.0
    Htt[:, i] = col[:nth]
    V[:, i] = col[nth:]
Htt = 0.5 * (Htt + Htt.T)
tr_marg = float(np.trace(Htt))
diag_marg = np.diag(Htt).copy()
V = solve_triangular(L, V, lower=True, overwrite_b=True, check_finite=False)
del L
for a in range(0, nth, 256):
    Htt[:, a:a + 256] -= V.T @ V[:, a:a + 256]
del V
S = 0.5 * (Htt + Htt.T)
del Htt
print(f"reduced Hessian built, {time.time() - t0:.0f}s", flush=True)
diag_s = np.diag(S).copy()
tr_s = float(np.trace(S))
out["pred_naive_q_mHa"] = mha(D * D / 24 * tr_marg)
out["pred_refit_q_mHa"] = mha(D * D / 24 * tr_s)
out["refit_energy_fraction"] = tr_s / tr_marg
print(f"quadratic model: naive q {out['pred_naive_q_mHa']:.2f} mHa, with exact refit {out['pred_refit_q_mHa']:.2f} mHa", flush=True)

# ---- spectrum, sphere bound, clipped existence thresholds
ev = np.linalg.eigvalsh(S)
ev = np.maximum(ev, 0.0)
n = nth
logvn = (n / 2) * log(pi) - lgamma(n / 2 + 1)
floor_ev = 1e-14 * ev.max()
logdet = float(np.sum(np.log(np.maximum(ev, floor_ev) / 2.0)))
sphere = n / (n + 2) * np.exp(-2 * logvn / n) * D * D * np.exp(logdet / n)
out["sphere_bound_q_mHa"] = mha(sphere)
out["eig_quantiles"] = {str(q): float(np.quantile(ev, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)}
out["eig_participation"] = float(ev.sum() ** 2 / np.sum(ev * ev))
cs = np.cumsum(np.sort(ev)[::-1]) / ev.sum()
out["eig_count_for_energy"] = {str(p): int(np.searchsorted(cs, p) + 1) for p in (0.5, 0.9, 0.99, 0.999)}


def existence(lmax_steps):
    """smallest excess eps^2 with one expected lattice point in the (clipped) ellipsoid 1/2 d^T S d <= eps^2."""
    c = np.exp(logvn / n)
    sq = np.sqrt(np.maximum(ev, floor_ev) / 2.0)

    def logcount(eps):
        return float(np.sum(np.log(np.minimum(c * eps / (sq * D), lmax_steps))))
    lo, hi = 1e-12, 10.0
    if logcount(hi) < 0:
        return float("nan")
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if logcount(mid) > 0:
            hi = mid
        else:
            lo = mid
    return hi * hi


out["existence_q_mHa"] = {str(l): mha(existence(l)) for l in (1e9, 64, 16, 4, 2)}
print("sphere bound q", out["sphere_bound_q_mHa"], "existence (clip steps)", out["existence_q_mHa"],
      "participation", round(out["eig_participation"], 1), out["eig_count_for_energy"], flush=True)

# ---- Babai pivots for several lock orders
eps_r = 1e-12 * tr_s / n


def pivots(lock_order):
    perm = np.asarray(lock_order)[::-1]
    A = S[np.ix_(perm, perm)].copy()
    A[np.diag_indices(n)] += eps_r
    Lc = cholesky(A, lower=True, overwrite_a=True, check_finite=False)
    d = np.empty(n)
    d[perm] = np.diag(Lc) ** 2
    return d, Lc, perm


rng = np.random.default_rng(0)
orders = {"natural": np.arange(n), "marg_stiff_first": np.argsort(-diag_s), "marg_soft_first": np.argsort(diag_s),
          "random": rng.permutation(n)}
# conditional (V-BLAST) orders by rank-one downdates of the inverse
Pinv = np.linalg.inv(S + eps_r * np.eye(n))
alive = np.ones(n, dtype=bool)
vb, gm = [], []
cond_full = 1.0 / np.diag(Pinv)
out["cond_over_marg_quantiles"] = {str(q): float(np.quantile(cond_full / np.maximum(diag_s, 1e-300), q))
                                   for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
top = np.argsort(-diag_s)[: max(1, n // 100)]
out["cond_over_marg_top1pct_stiff"] = float(np.sum(cond_full[top]) / np.sum(diag_s[top]))
for mode, store in (("max", vb),):
    P = Pinv.copy()
    alive[:] = True
    for _ in range(n):
        dd = np.where(alive, np.diag(P), np.inf)
        i = int(np.argmin(dd))                    # largest conditional pivot 1/P_ii first
        store.append(i)
        P -= np.outer(P[:, i], P[i, :]) / P[i, i]
        alive[i] = False
    del P
del Pinv
orders["vblast_cond_stiff_first"] = np.array(vb)
out["babai"] = {}
keep = {}
for name, od in orders.items():
    d, Lc, perm = pivots(od)
    out["babai"][name] = {"pred_q_mHa": mha(D * D / 24 * float(d.sum())), "sum_over_trS": float(d.sum() / tr_s)}
    print(f"Babai {name:26s} predicted q {out['babai'][name]['pred_q_mHa']:8.3f} mHa   sum d / tr S = {d.sum() / tr_s:.4f}", flush=True)
    if name in ("marg_stiff_first", "vblast_cond_stiff_first", "marg_soft_first"):
        keep[name] = (Lc, perm)
    else:
        del Lc
T.dump(f"t04_lattice_{basin}_b{bits}.json", out)

# ---- one-shot linear Babai point on the TRUE objective
def refit(q):
    U, _ = ch.decode(q * D)
    Wn, f, _ = md.w_solve(U, W0, sweeps=400, tol=1e-13)
    return 1e3 * float(np.sqrt(f))


q_near = np.rint(th0 / D).astype(np.int64)
out["true_nearest_refit_mHa"] = refit(q_near)
quad = lambda e: float(np.sqrt(max(e * e - e_cont * e_cont, 0.0)))
out["true_nearest_refit_q"] = quad(out["true_nearest_refit_mHa"])
print(f"TRUE nearest+refit {out['true_nearest_refit_mHa']:.3f} (q {out['true_nearest_refit_q']:.3f})", flush=True)
out["oneshot"] = {}
for name, (Lc, perm) in keep.items():
    t = (th0.ravel() / D)[perm]
    zq = np.zeros(n)
    resid = np.zeros(n)                          # running sum_{i>j} L_ij (t_i - z_i)
    pred = 0.0
    maxshift = 0.0
    for j in range(n - 1, -1, -1):
        c = t[j] + resid[j] / Lc[j, j]
        zq[j] = np.rint(c)
        maxshift = max(maxshift, abs(zq[j] - t[j]))
        dlt = t[j] - zq[j]
        pred += (Lc[j, j] * (c - zq[j])) ** 2
        resid[:j] += Lc[j, :j] * dlt
    q = np.empty(n, dtype=np.int64)
    q[perm] = zq.astype(np.int64)
    q = q.reshape(th0.shape)
    e = refit(q)
    moved = np.abs(q - th0 / D)
    out["oneshot"][name] = {"true_refit_mHa": e, "true_q": quad(e), "pred_q_mHa": mha(0.5 * D * D * pred),
                            "max_steps_from_optimum": float(moved.max()), "frac_moved_gt_half_step": float(np.mean(moved > 0.5)),
                            "rms_steps": float(np.sqrt(np.mean(moved ** 2)))}
    print(f"one-shot Babai {name:26s} TRUE {e:9.3f} (q {quad(e):8.3f})  predicted q {out['oneshot'][name]['pred_q_mHa']:.3f}"
          f"  max |dq| {moved.max():.1f} steps, rms {out['oneshot'][name]['rms_steps']:.2f}", flush=True)
    np.save(T.CACHE / f"oneshot_{name}_{basin}_b{bits}.npy", q)
T.dump(f"t04_lattice_{basin}_b{bits}.json", out)
print(f"done {time.time() - t0:.0f}s", flush=True)
