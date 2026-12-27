"""t09 -- constructive-discrepancy quantiser: stiff-subspace Newton correction + soft-subspace random walk with
absorbing grid faces (Lovett-Meka edge walk in the metric of the reduced Hessian).

Quadratic model in grid units:  excess f(x) = 1/2 D^2 (x - t)^T S (x - t),  t = theta*/D,  x in the cell [floor t, ceil t].
Stage (free set F):  eigendecompose S_FF; protect its top K = protect*|F| eigen-directions;
   (1) Newton correction of the free coordinates inside the protected subspace (cancels the stiff gradient left by
       the coordinates frozen so far; tiny displacements),
   (2) Brownian walk of the free coordinates inside the complementary (soft) subspace; a coordinate that reaches a
       face of its cell is frozen on the grid.
When a fraction `freeze` of F is frozen the stage ends and S_FF is re-diagonalised.  The last n_min coordinates are
rounded by Babai (stiff first).  Every table is then evaluated on the TRUE objective (exact weight re-solve) and
polished by the exact +-1 local search.

usage: python t09_edgewalk.py BASIN bits [protect] [freeze] [seeds]
"""
import sys
import time

import tlab as T
import numpy as np

basin = sys.argv[1]
bits = int(sys.argv[2])
protect = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
freeze = float(sys.argv[4]) if len(sys.argv) > 4 else 0.12
seeds = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0]
z = np.load(T.CACHE / f"basin_{basin}.npz")
m = T.load_m(24)
md = T.Model(m, z["tie"], z["W"].shape[2])
ch = T.Chart(T.balanced_tree(md.n), bits)
U0, W0 = z["U"], z["W"]
th0 = ch.encode(U0)
e_cont = md.e2(U0, W0)
PT = T.ProbTheta(md, ch)
t0 = time.time()
sfile = T.CACHE / f"S_{basin}.npy"
if sfile.exists():
    S = np.load(sfile)
else:
    S, _ = T.reduced_hessian(PT, PT.join(th0, W0))
    np.save(sfile, S)
n = S.shape[0]
D = ch.step
t = th0.ravel() / D
quad = lambda e: float(np.sqrt(max(e * e - e_cont * e_cont, 0.0)))
mha = lambda ex: 1e3 * float(np.sqrt(max(ex, 0.0)))
print(f"{basin} bits {bits}: e_cont {e_cont:.3f}, n {n}, S ready {time.time() - t0:.0f}s", flush=True)
out = {"basin": basin, "bits": bits, "protect": protect, "freeze": freeze, "e_cont_mHa": e_cont, "runs": []}


def model_excess(x):
    d = x - t
    return 0.5 * D * D * float(d @ (S @ d))


def true_e(x):
    q = np.rint(x).astype(np.int64).reshape(th0.shape)
    U, _ = ch.decode(q * D)
    W, f, _ = md.w_solve(U, W0, sweeps=400, tol=1e-13)
    return 1e3 * float(np.sqrt(f)), q, W


def gls(q, W, rounds=4, sweeps=8, seed=0):
    rng = np.random.default_rng(seed)
    q = q.copy()
    na = md.n - 1
    ar = np.arange(na)
    e = None
    for rd in range(rounds):
        U, _ = ch.decode(q * D)
        Z = md.pack(U)
        Y3 = np.matmul(W.transpose(0, 2, 1), Z[md.tie])
        Y = Y3.reshape(md.R * md.C, -1)
        E = md.m - Y.T @ Y
        f = float(np.sum(E * E))
        A = md.scat @ np.matmul(W, Y3).reshape(md.R * md.B, -1)
        Lam = np.zeros((md.N, md.N))
        for r in range(md.R):
            tt = md.tie[r]
            Lam[np.ix_(tt, tt)] += W[r] @ W[r].T
        s = np.diag(Lam).copy()
        moved_rd = 0
        for sw in range(sweeps):
            moved = 0
            for d in rng.permutation(md.N):
                cand = np.repeat(q[d][None, :], 2 * na, axis=0)
                cand[ar, ar] += 1
                cand[na + ar, ar] -= 1
                dp = md.pack(ch.decode(cand * D)[0]) - Z[d]
                a = A[d]
                n2 = np.sum(dp * dp, axis=1)
                da = dp @ a
                df = (-4.0 * (dp @ (E @ a)) - 2.0 * s[d] * np.sum((dp @ E) * dp, axis=1) + 2.0 * n2 * (a @ a)
                      + 2.0 * da * da + s[d] ** 2 * n2 * n2 + 4.0 * s[d] * da * n2)
                j = int(np.argmin(df))
                if df[j] < -1e-10 * f:
                    dl = dp[j]
                    q[d] = cand[j]
                    E -= np.outer(dl, a) + np.outer(a, dl) + s[d] * np.outer(dl, dl)
                    A += np.outer(Lam[:, d], dl)
                    Z[d] += dl
                    f += df[j]
                    moved += 1
            moved_rd += moved
            if moved == 0:
                break
        Wn, fw, _ = md.w_solve(ch.decode(q * D)[0], W, sweeps=400, tol=1e-13)
        W, e = Wn, 1e3 * float(np.sqrt(fw))
        if moved_rd == 0:
            break
    return q, W, e


def edge_walk(seed, gamma=0.08, n_min=24):
    rng = np.random.default_rng(seed)
    x = t.copy()
    lo = np.floor(t)
    hi = lo + 1.0
    free = np.ones(n, dtype=bool)
    stages = 0
    while free.sum() > n_min:
        F = np.flatnonzero(free)
        nf = F.size
        ev, V = np.linalg.eigh(S[np.ix_(F, F)])
        K = min(int(protect * nf), nf - 1)
        Vk, evk = V[:, nf - K:], np.maximum(ev[nf - K:], 1e-300)
        Vs = V[:, :nf - K]
        # (1) stiff-subspace Newton correction for the free coordinates
        gF = (S[F] @ (x - t))
        x[F] -= Vk @ ((Vk.T @ gF) / evk)
        out_cell = (x[F] < lo[F]) | (x[F] > hi[F])
        lo[F[out_cell]] = np.floor(x[F[out_cell]])
        hi[F[out_cell]] = lo[F[out_cell]] + 1.0
        # (2) soft-subspace walk with absorbing faces
        alive = np.ones(nf, dtype=bool)
        goal = int(nf * (1.0 - freeze))
        xf, lof, hif = x[F].copy(), lo[F], hi[F]
        # orthonormal basis Q of the constraint span {protected eigen-directions} + {e_i : i frozen in this stage};
        # walk directions are g = z - Q Q^T z, hence exactly zero on frozen coordinates and exactly soft.
        Q = np.zeros((nf, K + (nf - goal) + 8))
        Q[:, :K] = Vk
        nq = K
        for it in range(200000):
            if alive.sum() <= goal:
                break
            zz = rng.normal(size=nf)
            g = zz - Q[:, :nq] @ (Q[:, :nq].T @ zz)
            g *= alive
            gm = float(np.abs(g).max())
            if gm < 1e-14:
                break
            pos = alive & (g > 0)
            neg = alive & (g < 0)
            tm = np.inf
            if pos.any():
                tm = min(tm, float(np.min((hif[pos] - xf[pos]) / g[pos])))
            if neg.any():
                tm = min(tm, float(np.min((lof[neg] - xf[neg]) / g[neg])))
            step = min(gamma / gm, max(tm, 0.0))
            xf += step * g
            hit = alive & ((xf >= hif - 1e-9) | (xf <= lof + 1e-9))
            if hit.any():
                xf[hit] = np.rint(xf[hit])
                alive[hit] = False
                for i in np.flatnonzero(hit):
                    w = -Q[:, :nq] @ Q[i, :nq]
                    w[i] += 1.0
                    nw = float(np.linalg.norm(w))
                    if nw > 1e-8 and nq < Q.shape[1]:
                        Q[:, nq] = w / nw
                        nq += 1
        x[F] = xf
        free[F[~alive]] = False
        stages += 1
    # final Babai on the remaining coordinates (stiff first, others fixed)
    F = np.flatnonzero(free)
    order = F[np.argsort(-np.diag(S)[F])]
    rest = list(order)
    while rest:
        i = rest[0]
        idx = np.array(rest)
        gF = S[idx] @ (x - t)
        x[idx] -= np.linalg.solve(S[np.ix_(idx, idx)] + 1e-12 * np.eye(idx.size), gF)
        x[i] = np.rint(x[i])
        rest = rest[1:]
    return x, stages


for seed in seeds:
    t1 = time.time()
    x, stages = edge_walk(seed)
    pred = mha(model_excess(x))
    e, q, W = true_e(x)
    qg, Wg, eg = gls(q, W)
    shift = np.abs(x - t)
    rec = {"seed": seed, "stages": stages, "pred_q_mHa": pred, "true_mHa": e, "true_q": quad(e), "gls_mHa": eg, "gls_q": quad(eg),
           "max_shift_steps": float(shift.max()), "rms_shift_steps": float(np.sqrt(np.mean(shift ** 2))), "seconds": time.time() - t1}
    out["runs"].append(rec)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    np.savez(T.CACHE / f"edgewalk_{basin}_b{bits}_p{protect:g}_s{seed}.npz", q=qg, W=Wg)
    T.dump(f"t09_edgewalk_{basin}_b{bits}_p{protect:g}_f{freeze:g}.json", out)
print("done")
